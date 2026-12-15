"""The coupled sea ice's start on the coupled ocean's mesh (X3-a, step 1): ``seaice_init_mesh`` ported
(:mod:`woof.hex.mpas_seaice.mesh_init_v842`), the sea ice's pools on the culled ocean init, WOOF's named
initial condition (:mod:`woof.hex.coupled.seaice_start`), and v8.4.2's sea ice under E3SM's cap
(:class:`woof.hex.coupled.hybrid_seaice.HybridSeaIce`) running from it.

The mesh tests use ``WOOF_X1_AQUA_MESH`` (x1.2562) culled to a synthetic continent; without it they skip.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest


def _mesh() -> Path:
    raw = os.environ.get("WOOF_X1_AQUA_MESH")
    if not raw or not Path(raw).is_file():
        pytest.skip("WOOF_X1_AQUA_MESH names no mesh file")
    return Path(raw)


def test_the_thickness_ladder():
    from woof.hex.coupled.seaice_start import ThicknessSource
    lat = np.radians([80.0, 75.0, -70.0, -65.0, 0.0])
    h, given = ThicknessSource().thickness(lat)
    assert h.tolist() == [1.0, 1.0, 0.5, 0.5, 1.0] and not given.any()
    h, given = ThicknessSource(given=np.array([2.5, 0.0, np.nan, 1.5, -1.0])).thickness(lat)
    assert h.tolist() == [2.5, 1.0, 0.5, 1.5, 1.0] and given.tolist() == [True, False, False, True, False]
    h, _ = ThicknessSource(name="osisaf", default_north=2.0, default_south=0.3).thickness(lat)
    assert h.tolist() == [2.0, 2.0, 0.3, 0.3, 2.0]


def test_the_cull_keeps_iced_water_only_when_asked():
    from woof.hex.mpas_ocean import global_init_v842 as gi
    # a ring of 8 cells: 0-1 land, 2-3 iced water, 4-7 open water
    n = 8
    coc = np.zeros((n, 2), dtype=np.int64)
    for i in range(n):
        coc[i] = ((i - 1) % n + 1, (i + 1) % n + 1)
    land = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    xice = np.array([0, 0, 0.8, 0.4, 0, 0, 0, 0])
    plain = gi.coupled_keep_mask(cells_on_cell=coc, n_edges_on_cell=np.full(n, 2), landmask=land, xice=xice)
    kept = gi.coupled_keep_mask(cells_on_cell=coc, n_edges_on_cell=np.full(n, 2), landmask=land, xice=xice,
                                keep_sea_ice=True)
    assert np.flatnonzero(plain).tolist() == [4, 5, 6, 7]
    assert np.flatnonzero(kept).tolist() == [2, 3, 4, 5, 6, 7]


@pytest.fixture(scope="module")
def ocean_init(tmp_path_factory):
    from woof.hex.coupled import aquaplanet_ocean
    from woof.hex.mpas_ocean import cull_v842
    mesh, attributes = cull_v842.read_mesh(_mesh())
    x, y, z = (np.asarray(mesh[k], dtype=np.float64) for k in ("xCell", "yCell", "zCell"))
    r = np.sqrt(x * x + y * y + z * z)
    land = ((z / r > 0.35) & (x / r > -0.2)) | ((y / r > 0.6) & (np.abs(z / r) < 0.3))
    out = tmp_path_factory.mktemp("x3a")
    culled = cull_v842.cull_mesh(mesh, land.astype(np.int32), attributes=attributes)
    cull_v842.write_culled_mesh(out / "ocean_mesh.nc", culled)
    return aquaplanet_ocean.build(out / "ocean_mesh.nc", out / "ocean.init.nc")


def _start(ocean_init, *, given=None):
    import cupy as cp
    from woof.hex.coupled import seaice_start as ss
    configs = ss.seaice_configs(start_time="0001-01-01_00:00:00", dt=1800.0)
    pools = ss.build_pools(ocean_init, configs)
    n = int(pools["mesh"]["nCellsSolve"])
    lat = cp.asnumpy(pools["mesh"]["latCell"][:n])
    frac = np.where(np.abs(lat) > np.radians(60.0), 0.9, np.where(np.abs(lat) > np.radians(55.0), 0.3, 0.0))
    inputs = ss.SeaIceStartInputs(fraction=frac, air_temperature=np.full(n, 250.0), snow_depth=np.full(n, 0.15),
                                  thickness=ss.ThicknessSource(given=given))
    receipt = ss.initialize(pools, configs, inputs)
    return pools, configs, inputs, receipt, lat


def test_the_mesh_init_is_v842s_arithmetic(ocean_init):
    import cupy as cp
    from woof.hex.coupled import seaice_start as ss
    from woof.hex.mpas_ocean import stream_io_v842
    from woof.hex.mpas_seaice import mesh_init_v842 as mi
    config = stream_io_v842.default_config()
    host, geometry = stream_io_v842.read_input(ocean_init, config=config, precision="r8")
    om = host["mesh"]
    configs = ss.seaice_configs(start_time="0001-01-01_00:00:00", dt=1800.0)
    pools = ss.build_pools(ocean_init, configs)
    m = pools["mesh"]
    for name in ("xCell", "areaCell", "cellsOnVertex", "kiteAreasOnVertex", "dvEdge", "latVertex"):
        assert np.array_equal(cp.asnumpy(m[name]), np.asarray(om[name])), name    # the ocean's words
    mi.initialize(pools, configs)
    nc, nv, ne = int(om["nCells"]), int(om["nVertices"]), int(om["nEdges"])
    old, new = float(geometry["mesh:sphere_radius"]), mi.EARTH_RADIUS
    # rescale_mesh, element by element as the Fortran writes it
    for space, n in (("Cell", nc), ("Vertex", nv), ("Edge", ne)):
        x, y, z = (np.asarray(om[f"{c}{space}"], dtype=np.float64)[:n] for c in "xyz")
        norm = np.sqrt(x * x + y * y + z * z)
        for c, v in zip("xyz", (x, y, z)):
            assert np.array_equal(cp.asnumpy(m[f"{c}{space}"])[:n], (v / norm) * new)
    assert np.array_equal(cp.asnumpy(m["areaCell"])[:nc], (np.asarray(om["areaCell"])[:nc] / old ** 2) * new ** 2)
    kites = (np.asarray(om["kiteAreasOnVertex"])[:nv] / old ** 2) * new ** 2
    tri = np.zeros(nv)
    for k in range(kites.shape[1]):
        tri = tri + kites[:, k]
    assert np.array_equal(cp.asnumpy(m["areaTriangle"])[:nv], tri)
    assert np.array_equal(cp.asnumpy(m["dcEdge"])[:ne], (np.asarray(om["dcEdge"])[:ne] / old) * new)
    assert configs["mesh:sphere_radius"] == new
    # init_boundary, loop for loop
    cov, coc, coe = (np.asarray(om[k]) for k in ("cellsOnVertex", "cellsOnCell", "cellsOnEdge"))
    neoc = np.asarray(om["nEdgesOnCell"])
    want_v = [int(sum(1 <= int(c) <= nc for c in cov[v]) == cov.shape[1]) for v in range(nv)]
    want_c = [int(all(int(coc[c, j]) <= nc for j in range(int(neoc[c])))) for c in range(nc)]
    want_e = [int(all(int(c) <= nc for c in coe[e, :2])) for e in range(ne)]
    b = pools["boundary"]
    assert cp.asnumpy(b["interiorVertex"])[:nv].tolist() == want_v and 0 < sum(want_v) < nv
    assert cp.asnumpy(b["interiorCell"])[:nc].tolist() == want_c and 0 < sum(want_c) < nc
    assert cp.asnumpy(b["interiorEdge"])[:ne].tolist() == want_e
    # the Coriolis parameter: glibc's sin under the opt-in, the correctly rounded one without (an ulp apart)
    f = cp.asnumpy(m["fVertex"])[:nv]
    ref = (2.0 * mi.OMEGA) * np.sin(np.asarray(om["latVertex"], dtype=np.float64)[:nv])
    assert np.all(np.abs(f - ref) <= 2.0 * np.spacing(np.abs(ref)))


def test_the_named_start_puts_the_ice_in_its_category(ocean_init):
    import cupy as cp
    pools, configs, inputs, receipt, lat = _start(ocean_init, given=None)
    n = lat.size
    t = pools["tracers"]
    area = cp.asnumpy(t["iceAreaCategory"])[:n, :, 0]
    vol = cp.asnumpy(t["iceVolumeCategory"])[:n, :, 0]
    snow = cp.asnumpy(t["snowVolumeCategory"])[:n, :, 0]
    limits = cp.asnumpy(pools["initial"]["categoryThicknessLimits"])
    frac = inputs.fraction
    iced = frac > 0
    assert receipt["iced_cells"] == int(iced.sum()) > 0 and receipt["initial_condition"] == "woof_named"
    np.testing.assert_array_equal(area.sum(axis=1), np.where(iced, frac, 0.0))
    h = np.where(lat >= 0, 1.0, 0.5)
    for c in np.flatnonzero(iced):
        k = int(np.flatnonzero(area[c])[0])
        assert limits[k] <= h[c] < limits[k + 1]
        assert vol[c, k] == frac[c] * h[c] and snow[c, k] == min(frac[c] * 0.15, 0.2 * vol[c, k])
    assert not area[~iced].any() and not vol[~iced].any()
    # the aggregate is v8.4.2's (init_ice_state's tail)
    agg = cp.asnumpy(pools["tracers_aggregate"]["iceAreaCell"])[:n]
    np.testing.assert_allclose(agg, area.sum(axis=1), rtol=0, atol=1e-15)
    tsfc = cp.asnumpy(t["surfaceTemperature"])[:n, :, 0]
    tf = cp.asnumpy(pools["ocean_coupling"]["seaFreezingTemperature"])[:n]
    assert np.all(tsfc[~iced] == tf[~iced, None])
    assert np.all(tsfc[iced][area[iced] > 0] < 0.0)


def test_a_given_thickness_is_used_where_positive(ocean_init):
    import cupy as cp
    n_probe = _start(ocean_init)[4].size
    given = np.full(n_probe, 3.0)
    given[::2] = 0.0
    pools, _, inputs, receipt, lat = _start(ocean_init, given=given)
    vol = cp.asnumpy(pools["tracers"]["iceVolumeCategory"])[:n_probe, :, 0].sum(axis=1)
    iced = inputs.fraction > 0
    h = np.where(given > 0, 3.0, np.where(lat >= 0, 1.0, 0.5))
    np.testing.assert_array_equal(vol[iced], inputs.fraction[iced] * h[iced])
    assert receipt["thickness_given_cells"] == int((iced & (given > 0)).sum())


def test_the_hybrid_sea_ice_runs_from_the_named_start(ocean_init):
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.coupled.hybrid_seaice import HybridSeaIce
    pools, configs, inputs, _, lat = _start(ocean_init)
    ice = HybridSeaIce(pools=pools, configs=configs, x2i_fields=ha.LISTS["x2i"], i2x_fields=ha.LISTS["i2x"],
                       ice_cpl_dt=3600, sphere_radius=float(configs["mesh:sphere_radius"]),
                       metric_libm="correctly-rounded")
    names, out = ha.LISTS["x2i"], ha.LISTS["i2x"]
    x2i = np.zeros((lat.size, len(names)))
    for k, v in {"Sa_z": 10.0, "So_s": 34.0, "Faxa_lwdn": 250.0, "So_t": 271.2, "Sa_u": 5.0, "Sa_tbot": 250.0,
                 "Sa_ptem": 250.0, "Sa_shum": 5.0e-4, "Sa_dens": 1.3, "Faxa_snow": 1.0e-5, "Faxa_swvdr": 40.0,
                 "Faxa_swndr": 40.0, "Faxa_swvdf": 20.0, "Faxa_swndf": 20.0}.items():
        x2i[:, names.index(k)] = v
    i2x0 = cp.asnumpy(ice.initial_i2x())
    np.testing.assert_allclose(i2x0[:, out.index("Si_ifrac")], inputs.fraction, rtol=0, atol=1e-15)
    for w in range(2):
        i2x = cp.asnumpy(ice.run_window(cp.asarray(x2i), 100.0 + w))
    ifrac = i2x[:, out.index("Si_ifrac")]
    iced = inputs.fraction > 0
    # the ice stays where it started, but for what the advection carries over its edge in two windows
    assert ifrac[~iced].max() < 1.0e-2 and np.all(ifrac[iced] > 0.0)
    np.testing.assert_allclose(ifrac.sum(), inputs.fraction.sum(), rtol=1.0e-3)
    assert np.all(np.isfinite(i2x)) and np.all(i2x[iced, out.index("Si_t")] < 273.15)
