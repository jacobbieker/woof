"""Ocean mesh geography (``woof.hex.mpas_ocean.geography``, plan S1a): density builders, the ocean
mesh-quality gates and the CFL report, on synthetic bathymetry and analytic meshes with known answers.

THE BREAKAGES THESE PREVENT
---------------------------
1. A coast refinement painted on land, or on water farther offshore than asked.
2. A slope builder that refines flat abyssal plains (it must follow H / |grad H|).
3. An RRS law that is not MPAS-Tools' (equator and pole swapped, or a different power).
4. A strait refined to fewer than three cells across without being a declared critical passage.
5. A quality gate that passes a cell with one ocean neighbour, or a CFL report whose binding cell is
   not the smallest deep one.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from woof.hex import density as dens
from woof.hex.mpas_ocean import geography as geo
from woof.hex.mpas_ocean.global_init_v842 import Bathymetry

SMALL = dict(max_raster_cells=400_000)


def _bathy(elevation_fn, south=30.0, north=40.0, west=-10.0, east=0.0, step=0.02):
    lat = np.arange(south + step / 2, north, step)
    lon = np.arange(west + step / 2, east, step)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return Bathymetry(lat=lat, lon=lon, elevation=elevation_fn(la, lo).astype(np.float32), source="synthetic")


def _km(lat0, lon0, lat1, lon1):
    a, b = dens._xyz(np.array([lat0]), np.array([lon0])), dens._xyz(np.array([lat1]), np.array([lon1]))
    return float(2 * dens.EARTH_RADIUS_KM * np.arcsin(np.linalg.norm(a - b) / 2))


# ---------------------------------------------------------------- builders


def test_coast_refines_only_ocean_near_the_shore():
    # land east of -5 E, ocean (4000 m) west of it
    b = _bathy(lambda la, lo: np.where(lo > -5.0, 100.0, -4000.0))
    src = geo.coast_source(b, fine_km=2.0, within_km=20.0)
    lat, lon, s = src.lat, src.lon, src.spacing_km
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    painted = np.isfinite(s)
    assert painted.any() and np.all(s[painted] == 2.0)
    assert np.all(lo[painted] < -5.0), "coast painted on land"
    km_off = (-5.0 - lo[painted]) * dens.KM_PER_DEG * np.cos(np.radians(la[painted]))
    assert km_off.max() <= 20.0 + 1.5, km_off.max()
    # an ocean point well offshore is not painted
    far = (lo < -6.0)
    assert not painted[far].any()


def test_coast_refuses_a_region_without_a_shore():
    b = _bathy(lambda la, lo: np.full(la.shape, -3000.0))
    with pytest.raises(geo.GeographyRefusal, match="no shoreline"):
        geo.coast_source(b, fine_km=2.0)


def test_slope_follows_the_topographic_length():
    # a linear slope dH/dx = 0.02 from 200 m at -10 E to deeper eastward: L = H / 0.02
    def elev(la, lo):
        x_m = (lo + 10.0) * dens.KM_PER_DEG * 1000.0 * np.cos(np.radians(35.0))
        return -(200.0 + 0.02 * x_m)
    b = _bathy(elev, south=34.9, north=35.1)
    src = geo.slope_source(b, fine_km=1.0, coarse_km=200.0, cells_per_scale=4.0)
    s = src.spacing_km
    mid = s.shape[0] // 2
    lon = src.lon
    for j in (s.shape[1] // 4, s.shape[1] // 2):
        h = 200.0 + 0.02 * (lon[j] + 10.0) * dens.KM_PER_DEG * 1000.0 * np.cos(np.radians(35.0))
        want = h / 0.02 / 1000.0 / 4.0
        assert s[mid, j] == pytest.approx(want, rel=0.02)


def test_slope_leaves_a_flat_plain_alone():
    b = _bathy(lambda la, lo: np.full(la.shape, -4000.0))
    src = geo.slope_source(b, fine_km=1.0, coarse_km=50.0)
    assert not np.isfinite(src.spacing_km).any()
    with pytest.raises(dens.DensityRefusal):
        src.finest_km()


def test_rrs_is_mpas_tools_law():
    lat = np.array([0.0, 30.0, 45.0, 90.0, -90.0])
    got = geo.rrs_spacing(lat, 30.0, 6.0)
    gamma = (6.0 / 30.0) ** 4
    want = 6.0 / ((1 - gamma) * np.sin(np.radians(np.abs(lat))) ** 4 + gamma) ** 0.25
    np.testing.assert_array_equal(got, want)
    assert got[0] == pytest.approx(30.0) and got[3] == pytest.approx(6.0)


def test_rrs_source_is_clipped_and_zonal():
    src = geo.rossby_source(fine_km=10.0, coarse_km=30.0, method="rrs", region=(-20, -60, 20, 60))
    s = src.spacing_km
    eq = s[np.abs(src.lat) < 1.0]
    assert np.all(np.isnan(eq) | (eq > 29.99))                 # the equator asks for about background
    finite = s[np.isfinite(s)]
    assert finite.min() >= 10.0 and finite.max() < 30.0
    rows = np.isfinite(s).all(axis=1)
    assert rows.any() and np.all(s[rows].max(axis=1) == s[rows].min(axis=1))


def test_physical_rossby_radius():
    # 45 N, 4000 m, N = 2.5e-3: c = N H / pi, Ld = c / sqrt(f^2 + 2 beta c)
    c = 2.5e-3 * 4000.0 / math.pi
    f = 2 * geo.OMEGA * math.sin(math.radians(45))
    beta = 2 * geo.OMEGA * math.cos(math.radians(45)) / (dens.EARTH_RADIUS_KM * 1000)
    want = c / math.sqrt(f * f + 2 * beta * c) / 1000
    assert float(geo.rossby_radius_km(45.0, 4000.0)) == pytest.approx(want, rel=1e-12)
    # on the equator f = 0: the equatorial radius sqrt(c / 2 beta)
    b0 = 2 * geo.OMEGA / (dens.EARTH_RADIUS_KM * 1000)
    assert float(geo.rossby_radius_km(0.0, 4000.0)) == pytest.approx(math.sqrt(c / (2 * b0)) / 1000, rel=1e-12)


def test_physical_rossby_needs_bathymetry():
    with pytest.raises(geo.GeographyRefusal, match="needs bathymetry"):
        geo.rossby_source(fine_km=5.0, coarse_km=30.0, method="physical")


# ---------------------------------------------------------------- straits


def test_shipped_strait_table_loads():
    table = geo.load_straits()
    names = {s.name for s in table}
    assert {"Gibraltar", "Bosporus", "Lombok", "Florida Straits", "Yucatan Channel"} <= names
    gib = next(s for s in table if s.name == "Gibraltar")
    assert gib.sill_depth_m == 284.0 and not gib.critical
    assert gib.spacing_km() == pytest.approx(14.0 / 3)


def test_three_cells_across_unless_critical():
    table = {s.name: s for s in geo.load_straits()}
    with pytest.raises(geo.GeographyRefusal, match="critical passage"):
        table["Gibraltar"].spacing_km(2)
    assert table["Bosporus"].spacing_km(1) == pytest.approx(0.7)
    with pytest.raises(geo.GeographyRefusal):
        table["Bosporus"].spacing_km(0)


def test_strait_table_refusals(tmp_path):
    bad = tmp_path / "s.json"
    bad.write_text('{"schema": "other", "straits": []}')
    with pytest.raises(geo.GeographyRefusal, match="schema"):
        geo.load_straits(bad)
    bad.write_text('{"schema": "woof-hex.ocean-straits.v1", "straits": [{"name": "x", "axis": [[0, 0]], '
                   '"width_km": 1}]}')
    with pytest.raises(geo.GeographyRefusal, match="axis"):
        geo.load_straits(bad)
    with pytest.raises(geo.GeographyRefusal, match="no strait named"):
        geo.strait_sources(geo.load_straits(), names=["Atlantis"])


def test_gibraltar_raster_is_fine_on_the_axis_and_graded_away():
    (src,) = geo.strait_sources(geo.load_straits(), names=["Gibraltar"])
    raster = geo.ocean_density([src], background_km=30.0, **SMALL)
    r = raster.grid.rows_of(np.array([35.93]))[0]
    c = raster.grid.cols_of(np.array([-5.75]))[0]
    assert raster.spacing_km[r, c] == pytest.approx(14.0 / 3)
    assert float(raster.spacing_km.max()) == pytest.approx(30.0)
    assert dens.max_neighbour_gradient(raster.spacing_km, raster.grid) <= raster.policy.bound_per_cell


# ---------------------------------------------------------------- quality and CFL


@pytest.fixture(scope="module")
def sphere():
    from woof.hex.graded_mesh import graded_sphere_mesh
    return graded_sphere_mesh(level=3, zoom=1.0, radius=1.0, dtype=np.float64).arrays


def test_quality_of_a_near_uniform_sphere(sphere):
    report = geo.mesh_quality(sphere, one_based=False)
    v = report.values
    assert report.ok, report.failures
    assert v["min_triangle_quality"] > 0.8
    assert v["max_orthogonality"] < 1e-9          # a Voronoi edge lies in its centres' bisecting plane
    assert 1.0 <= v["max_neighbour_ratio"] < 1.15
    assert v["single_neighbour_count"] == 0


def test_quality_flags_a_one_neighbour_cell_unless_declared(sphere):
    coc = np.asarray(sphere["cellsOnCell"])
    keep = np.zeros(np.asarray(sphere["areaCell"]).shape[0], bool)
    keep[0] = True
    keep[coc[0, 0]] = True
    report = geo.mesh_quality(sphere, keep=keep, one_based=False)
    assert not report.ok and report.values["single_neighbour_count"] == 2
    ok = geo.mesh_quality(sphere, keep=keep, passage_cells=np.array([0, coc[0, 0]]), one_based=False)
    assert ok.values["single_neighbour_count"] == 0
    with pytest.raises(geo.GeographyRefusal, match="one ocean neighbour"):
        report.check()


def test_quality_flags_a_jump_in_cell_size(sphere):
    arrays = dict(sphere)
    area = np.array(arrays["areaCell"], copy=True)
    area[5] *= 1.5 ** 2
    arrays["areaCell"] = area
    report = geo.mesh_quality(arrays, one_based=False)
    assert any("neighbour spacing ratio" in f for f in report.failures)


def test_cfl_binding_cell_and_suggestions(sphere):
    n = np.asarray(sphere["areaCell"]).shape[0]
    depth = np.full(n, 100.0)
    depth[7] = 4000.0
    r = geo.cfl_report(sphere, depth, sphere_radius=geo.MPAS_SPHERE_RADIUS_M, one_based=False)
    coe = np.asarray(sphere["cellsOnEdge"])
    dc = np.asarray(sphere["dcEdge"]) * geo.MPAS_SPHERE_RADIUS_M
    edge_depth = np.maximum(depth[coe[:, 0]], depth[coe[:, 1]])
    want = float(np.min(dc / np.sqrt(geo.GRAVITY * edge_depth)))
    assert r["barotropic"]["limit_s"] == pytest.approx(want, rel=1e-14)
    assert r["barotropic"]["depth_m"] == 4000.0
    s = r["suggest"]
    assert s["config_btr_dt_s"] == pytest.approx(0.5 * want)
    assert s["config_dt_s"] <= r["e3sm_rule_dt_s"]
    assert s["btr_subcycles"] == math.ceil(s["config_dt_s"] / s["config_btr_dt_s"])
    assert not r["split_implicit_recommended"]          # ~900 km cells


def test_cfl_recommends_split_implicit_for_small_deep_cells(sphere):
    n = np.asarray(sphere["areaCell"]).shape[0]
    r = geo.cfl_report(sphere, np.full(n, 4000.0), sphere_radius=1000.0, one_based=False)  # sub-km cells
    assert r["split_implicit_recommended"] and r["split_implicit_edges"] > 0


QU240 = Path(os.environ.get("WOOF_MPAS_OCEAN_CULL_CACHE", Path.home() / ".cache" / "woof" / "mpas_ocean_cull"))


@pytest.mark.skipif(not (QU240 / "qu240_base_mesh.nc").exists(), reason="the QU240 base mesh is not cached")
def test_cfl_and_quality_on_qu240():
    from woof.hex.mpas_ocean import stream_io_v842
    r = geo.cfl_from_file(QU240 / "qu240_base_mesh.nc", depth_m=4000.0)
    assert 150.0 < r["dx_min_km"] < 260.0
    assert r["barotropic"]["limit_s"] == pytest.approx(r["barotropic"]["dcEdge_km"] * 1000 / math.sqrt(
        geo.GRAVITY * 4000.0))
    v, _, _ = stream_io_v842.read_mesh_file(QU240 / "qu240_base_mesh.nc", (
        "cellsOnVertex", "cellsOnEdge", "verticesOnEdge", "cellsOnCell", "nEdgesOnCell", "areaCell",
        "latCell", "lonCell", "latVertex", "lonVertex"))
    report = geo.mesh_quality(v)
    assert report.values["max_orthogonality"] < 1e-6
    assert report.values["min_triangle_quality"] > 0.6


# ---------------------------------------------------------------- cull, passages, sills, rx0 (S1b)


def _lat_lon_deg(sphere):
    return np.degrees(np.asarray(sphere["latCell"])), np.degrees(np.asarray(sphere["lonCell"]))


def _belt_depth(sphere, half_width=12.0):
    """4000 m ocean with a land belt |lat| < half_width: two ocean components, the north larger
    only by the jitter, so the test seeds explicitly where it matters."""
    lat, _ = _lat_lon_deg(sphere)
    return np.where(np.abs(lat) < half_width, np.nan, 4000.0)


def test_shipped_transects_load():
    t = geo.load_transects()
    kinds = {x.kind for x in t}
    names = {x.name for x in t}
    assert kinds == {"passage", "blockage"} and len(t) == 49
    assert "Strait of Gibralter Deepen 2" in names and "Black Sea Blockage" in names
    gib = next(x for x in t if x.name == "Strait of Gibralter Deepen 2")
    assert gib.kind == "passage" and gib.depth_m == 400.0


def test_transect_cells_are_a_connected_chain(sphere):
    lat, lon = _lat_lon_deg(sphere)
    t = geo.Transect("t", "passage", ((float(lat[3]), float(lon[3])), (float(lat[3]) + 40.0, float(lon[3]) + 30.0)))
    cells = geo.transect_cells(sphere, t, sphere_radius_km=dens.EARTH_RADIUS_KM)
    assert 3 in cells and cells.size >= 3
    keep = np.zeros(lat.size, bool)
    keep[cells] = True
    labels = geo.wet_components(sphere, keep, one_based=False)
    assert labels[keep].max() == 0, "a transect's cells must touch one another"


def test_flood_fill_keeps_the_seed_and_declared_basins(sphere):
    depth = _belt_depth(sphere)
    lat, _ = _lat_lon_deg(sphere)
    north = geo.ocean_cull_mask(sphere, depth, transects=[], seed=(60.0, 0.0), one_based=False)
    assert north.keep.any() and np.all(lat[north.keep] > 0)
    assert north.dropped_components == 1 and north.dropped_cells == int((lat < -12).sum())
    both = geo.ocean_cull_mask(sphere, depth, transects=[], seed=(60.0, 0.0),
                               basins=[("south", -60.0, 0.0)], one_based=False)
    assert both.keep.sum() == np.isfinite(depth).sum() and both.dropped_components == 0
    assert sorted(c["name"] for c in both.kept_components) == ["seed", "south"]
    with pytest.raises(geo.GeographyRefusal, match="dry cell"):
        geo.ocean_cull_mask(sphere, depth, transects=[], basins=[("land", 0.0, 0.0)], one_based=False)


def test_a_passage_joins_basins_and_a_blockage_splits_them(sphere):
    depth = _belt_depth(sphere)
    across = geo.Transect("cut", "passage", ((-30.0, 10.0), (30.0, 10.0)), depth_m=300.0)
    joined = geo.ocean_cull_mask(sphere, depth, transects=[across], seed=(60.0, 0.0),
                                 widen_poleward_deg=None, one_based=False)
    assert joined.dropped_components == 0 and joined.passage_cells.size > 0
    assert np.all(joined.passage_min_depth[joined.passage_cells] == 300.0)
    assert geo.mesh_quality(sphere, keep=joined.keep, passage_cells=joined.passage_cells,
                            one_based=False).values["single_neighbour_count"] == 0
    # a closed ring of blockage around the pole cuts the northern cap off the rest
    ocean = np.full(depth.size, 4000.0)
    ring = geo.Transect("ring", "blockage", tuple((50.0, float(lo)) for lo in range(-180, 181, 10)))
    split = geo.ocean_cull_mask(sphere, ocean, transects=[ring], seed=(-60.0, 0.0), one_based=False)
    lat, _ = _lat_lon_deg(sphere)
    assert split.dropped_components == 1 and not split.keep[lat > 70].any()
    assert split.keep[lat < 30].all()


def test_cull_mask_hash_is_stable_and_sensitive(sphere):
    depth = _belt_depth(sphere)
    a = geo.ocean_cull_mask(sphere, depth, transects=[], seed=(60.0, 0.0), one_based=False)
    b = geo.ocean_cull_mask(sphere, depth, transects=[], seed=(60.0, 0.0), one_based=False)
    c = geo.ocean_cull_mask(sphere, depth, transects=[], seed=(-60.0, 0.0), one_based=False)
    assert a.mask_sha256 == b.mask_sha256 != c.mask_sha256
    assert a.manifest()["mask_sha256"] == a.mask_sha256


def test_passage_cells_take_the_sill_not_the_mean(sphere):
    depth = _belt_depth(sphere)
    across = geo.Transect("cut", "passage", ((-30.0, 10.0), (30.0, 10.0)), depth_m=50.0)
    cull = geo.ocean_cull_mask(sphere, depth, transects=[across], seed=(60.0, 0.0),
                               widen_poleward_deg=None, one_based=False)
    # raw bathymetry: land over (and beyond) the belt's cells except a 0.5-degree-wide, 284 m deep channel along lon 10
    b = _bathy(lambda la, lo: np.where(np.abs(la) < 20.0, np.where(np.abs(lo - 10.0) < 0.25, -284.0, 50.0),
                                       -4000.0), south=-30, north=30, west=0, east=20, step=0.05)
    mean = depth.copy()
    belt = cull.passage_cells[np.isnan(depth[cull.passage_cells])]
    mean[belt] = 20.0           # what a cell mean of mostly-land would say
    out, report = geo.passage_depths(sphere, cull, mean, b, [across])
    assert np.all(out[belt] == 284.0)
    assert report["cells_changed"] == belt.size and report["max_deepening_m"] == 264.0
    # cells off the passages are untouched
    off = np.setdiff1d(np.arange(depth.size), cull.passage_cells)
    np.testing.assert_array_equal(out[off], mean[off])


def test_rx0_smoothing_raises_the_deep_side_and_keeps_sills(sphere):
    rng = np.random.default_rng(7)
    n = np.asarray(sphere["areaCell"]).shape[0]
    h = rng.uniform(50.0, 5000.0, n)
    keep = np.ones(n, bool)
    out, rep = geo.smooth_rx0(h, sphere, keep, rx0_max=0.2, one_based=False)
    coe = np.asarray(sphere["cellsOnEdge"])
    assert np.nanmax(geo.rx0(out[coe[:, 0]], out[coe[:, 1]])) <= 0.2 * (1 + 1e-12)
    assert np.all(out <= h) and out.min() == h.min()       # only deep cells move, upward
    assert rep["rx0_before"] > 0.2 and rep["rx0_after"] <= 0.2 * (1 + 1e-12)
    assert rep["volume_change_m3"] < 0 and rep["cells_modified"] > 0
    again, rep2 = geo.smooth_rx0(out, sphere, keep, rx0_max=0.2, one_based=False)
    np.testing.assert_array_equal(again, out)
    assert rep2["sweeps"] == 0


def test_rx0_smoothing_keeps_a_protected_thalweg(sphere):
    n = np.asarray(sphere["areaCell"]).shape[0]
    h = np.full(n, 100.0)
    h[0] = 600.0
    protect = np.zeros(n, bool)
    protect[0] = True
    out, _ = geo.smooth_rx0(h, sphere, np.ones(n, bool), protect=protect, one_based=False)
    assert out[0] == 600.0
    coe = np.asarray(sphere["cellsOnEdge"])
    assert np.nanmax(geo.rx0(out[coe[:, 0]], out[coe[:, 1]])) <= 0.2 * (1 + 1e-12)
