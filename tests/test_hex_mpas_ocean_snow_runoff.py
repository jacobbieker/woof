"""``--ocean-mode mpas-ocean`` (X3-b): the atmosphere's snow and the land's runoff reach the coupled ocean.

- snow: the frozen part of the step's precipitation (``sr``, as the atmosphere's Noah takes it) goes out as
  ``Faxa_snowc``/``Faxa_snowl``, the rest as rain; without ``sr`` everything is rain, word for word as before
  (the X1 aquaplanet's pinned digest is unchanged);
- runoff: each land cell's runoff goes to its nearest ocean cell over the mesh graph
  (:mod:`woof.hex.coupled.runoff_map`, carried in the ocean init), as r2x_o's ``Forr_rofl`` and so x2o's
  ``Foxx_rofl``; what the land sent is what the ocean got to rounding (``runoff_rel``);
- every window's books close with both in (heat, volume, salt, the exchange word for word), and a mid-window
  restart continues word for word.

The run tests use ``WOOF_X1_AQUA_MESH`` (x1.2562), culled to a synthetic continent, with the aquaplanet
column on the rest; without the mesh they skip. The ocean on a sphere at real(8) needs
``WOOF_GLIBC239_LIBM64=1`` for word-exact words (corrected mode runs without it).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

WINDOW_S = 1800.0
ATM_DT = 300.0
WINDOWS = 4
#: the continent run's words after WINDOWS windows (host and CUDA agree under WOOF_GLIBC239_LIBM64=1)
PINNED_DIGEST = "49e401484eaefa61da90f8bff4dc6edcfb949fea4fc0a2393ea898749ae96fec"


# ---------------------------------------------------------------------------------------------- the map alone


def _ring(n):
    """A ring of ``n`` cells (1-based cellsOnCell, two neighbours each)."""
    coc = np.zeros((n, 3), dtype=np.int64)
    for i in range(n):
        coc[i, 0], coc[i, 1] = (i - 1) % n + 1, (i + 1) % n + 1
    return coc, np.full(n, 2)


def test_nearest_ocean_is_the_graph_nearest_and_ties_go_to_the_earlier_seed():
    from woof.hex.coupled import runoff_map
    coc, ne = _ring(10)
    # ocean cells: atmosphere cells 0 and 5 (ocean 0 and 1); land 1..4 and 6..9
    got = runoff_map.nearest_ocean(cells_on_cell=coc, n_edges_on_cell=ne, ocean_cells=[0, 5],
                                   sources=[1, 2, 3, 4, 6, 7, 8, 9])
    # 2 and 8 are equidistant from both ... 2: from 0 (2 hops) and 5 (3 hops); 3: 3 hops from 0, 2 from 5
    assert got.tolist() == [0, 0, 1, 1, 1, 1, 0, 0]
    with pytest.raises(ValueError, match="reach no ocean"):
        cut = coc.copy()
        cut[3, :] = 0
        cut[2, 1] = 0
        cut[4, 0] = 0
        runoff_map.nearest_ocean(cells_on_cell=cut, n_edges_on_cell=ne, ocean_cells=[0], sources=[3])


def test_the_router_conserves_and_is_order_fixed():
    import cupy as cp
    from woof.hex.coupled import runoff_map
    from woof.hex.coupled import seq_diag_e3sm as sd
    rs = np.random.RandomState(7)
    n_ocean, n_src = 50, 400
    tgt = rs.randint(0, n_ocean, n_src)
    tgt[:120] = 3                                   # one coastal cell with a big basin behind it
    src = rs.permutation(1000)[:n_src]
    area = rs.random_sample(n_src) * 1e9 + 1e8
    ocean_area = rs.random_sample(n_ocean) * 1e9 + 1e8
    r = runoff_map.Router(src, tgt, area, ocean_area=ocean_area, n_atmosphere=1000)
    assert r.fan_in >= 120
    runoff = cp.asarray(rs.random_sample(n_src) * 5.0)
    flux = r.route(runoff, WINDOW_S)
    land = sd.area_integral(runoff, cp.asarray(area))
    sea = sd.area_integral(flux * WINDOW_S, cp.asarray(ocean_area))
    assert sd.relative_error(land, sea) <= 1.0e-15
    # the map's order, not the device's: the per-cell sums are the host's sequential ones
    want = np.zeros(n_ocean)
    mass = cp.asnumpy(runoff) * area
    for k in range(n_src):
        want[tgt[k]] = want[tgt[k]] + mass[k]
    assert np.array_equal(cp.asnumpy(flux), want / ocean_area / np.float64(WINDOW_S))
    assert np.all(cp.asnumpy(flux)[np.setdiff1d(np.arange(n_ocean), tgt)] == 0.0)


def test_snow_is_the_frozen_fraction_and_without_sr_all_is_rain():
    import cupy as cp
    from woof.hex.mpasphys.ocean_coupled_v842 import extract_mpas_step_fluxes
    n = 6
    z = cp.zeros(n)
    sfc = {"xland": z + 2.0, "xice": z.copy(), "sst": z + 290.0, "skintemp": z + 290.0}
    dp = {k: z + 1.0 for k in ("hfx", "lh", "qfx", "gsw", "glw", "ust", "t2m")}
    dp["t2m"] = z + 270.0
    dp["raincv"], dp["rainncv"] = cp.arange(n) * 0.1, cp.arange(n) * 0.3
    args = (sfc, dp, z + 3.0, z + 1.0, z + 1.0e5, 60.0, cp.ones(n, dtype=bool), cp)
    plain = extract_mpas_step_fluxes(*args, e3sm=True)["e3sm"]
    assert cp.array_equal(plain["Faxa_rainc"], dp["raincv"]) and cp.array_equal(plain["Faxa_rainl"], dp["rainncv"])
    assert not cp.any(plain["Faxa_snowc"]) and not cp.any(plain["Faxa_snowl"])
    dp["sr"] = cp.asarray([0.0, 0.25, 0.5, 1.0, 1.5, -1.0])
    split = extract_mpas_step_fluxes(*args, e3sm=True)["e3sm"]
    sr = cp.clip(dp["sr"], 0.0, 1.0)
    assert cp.array_equal(split["Faxa_snowl"], dp["rainncv"] * sr)
    assert cp.array_equal(split["Faxa_rainl"], dp["rainncv"] - dp["rainncv"] * sr)
    assert cp.array_equal(split["Faxa_snowc"], dp["raincv"] * sr)


# ---------------------------------------------------------------------------------------------- the coupled run


def _mesh() -> Path:
    raw = os.environ.get("WOOF_X1_AQUA_MESH")
    if not raw or not Path(raw).is_file():
        pytest.skip("WOOF_X1_AQUA_MESH names no mesh file")
    return Path(raw)


@pytest.fixture(scope="module")
def continent(tmp_path_factory):
    """x1.2562 culled to the water off a synthetic continent, the aquaplanet column on it, and its maps."""
    from woof.hex.coupled import aquaplanet_ocean, runoff_map
    from woof.hex.coupled.hex_atmosphere import CELL_MAP_ATTRIBUTE, CELL_MAP_VARIABLE
    from woof.hex.mpas_ocean import cull_v842, stream_io_v842
    mesh_path = _mesh()
    mesh, attributes = cull_v842.read_mesh(mesh_path)
    x, y, z = (np.asarray(mesh[k], dtype=np.float64) for k in ("xCell", "yCell", "zCell"))
    r = np.sqrt(x * x + y * y + z * z)
    land = ((z / r > 0.35) & (x / r > -0.2)) | ((y / r > 0.6) & (np.abs(z / r) < 0.3))
    landmask = land.astype(np.int32)
    out = tmp_path_factory.mktemp("x3b")
    culled = cull_v842.cull_mesh(mesh, landmask, attributes=attributes)
    ocean_mesh = out / "ocean_mesh.nc"
    cull_v842.write_culled_mesh(ocean_mesh, culled, cell_maps=False)
    init = aquaplanet_ocean.build(ocean_mesh, out / "ocean.init.nc")
    routing = runoff_map.variables(cells_on_cell=mesh["cellsOnCell"], n_edges_on_cell=mesh["nEdgesOnCell"],
                                   landmask=landmask, ocean_cells=culled.cell_to_old,
                                   source_area=np.asarray(mesh["areaCell"], dtype=np.float64))
    stream_io_v842.append_variables(init, {CELL_MAP_VARIABLE: (("nCells",), culled.cell_to_old.astype(np.int32), {}),
                                           **routing}, {CELL_MAP_ATTRIBUTE: np.int32(land.size)})
    return mesh, land, init


class ContinentAtmosphere:
    """The OML slot's MPAS pools on the whole atmosphere mesh: land cells (``xland = 1``) whose runoff rises
    each step, water cells with the scripted surface layer over the published SST, snow where cold."""

    def __init__(self, mesh, land, xp):
        n = int(land.size)
        self.n, self.xp = n, xp
        x, y, zc = (xp.asarray(np.asarray(mesh[k], dtype=np.float64)) for k in ("xCell", "yCell", "zCell"))
        r = xp.sqrt(x * x + y * y + zc * zc)
        rxy = xp.sqrt(x * x + y * y)
        self.coslat, self.sinlat2 = rxy / r, (zc / r) * (zc / r)
        self.coslon, self.sinlon = x / rxy, y / rxy
        self.land = xp.asarray(land)
        z = xp.zeros(n, dtype=xp.float64)
        self.pools = {
            "mesh": {"nCellsSolve": n, "areaCell": xp.asarray(np.asarray(mesh["areaCell"], dtype=np.float64))},
            "sfc_input": {"xland": xp.where(self.land, 1.0, 2.0), "xice": z.copy(), "sst": z + 300.0,
                          "skintemp": z + 300.0},
            "diag_physics": {k: z.copy() for k in ("hfx", "lh", "qfx", "gsw", "glw", "ust", "t2m", "sfc_emiss",
                                                   "swdown", "raincv", "rainncv", "sr", "sfcrunoff", "udrunoff")},
            "diag": {"uReconstructZonal": xp.zeros((1, n)), "uReconstructMeridional": xp.zeros((1, n)),
                     "surface_pressure": z + 101325.0},
        }
        self.k = 0

    def physics(self, dt: float) -> None:
        xp, p = self.xp, self.pools
        k = float(self.k)
        sst = p["sfc_input"]["sst"]
        d = p["diag_physics"]
        wave = self.coslon * (1.0 - k / 97.0) + self.sinlon * (k / 97.0)
        t2m = 299.0 - 30.0 * self.sinlat2 + 0.5 * wave
        u = 6.0 + 3.0 * self.coslon + 0.01 * k
        v = 2.0 * self.sinlon - 0.005 * k
        speed2 = u * u + v * v
        dT = sst - t2m
        d["t2m"][...] = t2m
        d["hfx"][...] = 1.2 * 1004.0 * 1.1e-3 * 0.1 * speed2 * dT
        d["qfx"][...] = xp.maximum(1.2e-6 * speed2 * (1.0 + 0.1 * dT), 0.0) * 1.0e-1
        d["lh"][...] = 2.5e6 * d["qfx"]
        d["gsw"][...] = xp.maximum(900.0 * self.coslat * wave, 0.0)
        d["swdown"][...] = d["gsw"] / 0.94
        d["glw"][...] = 330.0 + 40.0 * self.coslat
        d["ust"][...] = 0.03 * xp.sqrt(speed2)
        d["sfc_emiss"][...] = 0.98
        d["raincv"][...] = xp.maximum(2.0e-4 * dt * (self.coslat * wave - 0.2), 0.0)
        d["rainncv"][...] = 1.0e-5 * dt * (1.0 + self.sinlat2)
        # snow poleward of ~45 degrees, all of it poleward of ~65
        d["sr"][...] = xp.clip((self.sinlat2 - 0.5) * 3.0, 0.0, 1.0)
        # the land's accumulated runoff (Noah's sfcrunoff and udrunoff: totals since the start)
        d["sfcrunoff"][...] += xp.where(self.land, 2.0e-6 * dt * (1.0 + self.coslat), 0.0)
        d["udrunoff"][...] += xp.where(self.land, 5.0e-7 * dt * (1.0 + 0.5 * wave * wave), 0.0)
        p["diag"]["uReconstructZonal"][0] = u
        p["diag"]["uReconstructMeridional"][0] = v
        p["diag"]["surface_pressure"][...] = 101325.0 - 500.0 * self.sinlat2
        self.k += 1


def _coupled(continent):
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    mesh, land, init = continent
    ocean = ha.build_ocean(init, window_s=WINDOW_S, physics_mode="correct")
    run = ha.MpasOceanCoupled({"init": str(init), "coupling_seconds": WINDOW_S, "physics_mode": "correct"},
                              ocean=ocean)
    return run, ContinentAtmosphere(mesh, land, cp)


def _run(run, atm, steps: int) -> None:
    for _ in range(steps):
        atm.physics(ATM_DT)
        run.step(atm.pools, ATM_DT)


def _digest(run, atm) -> str:
    import cupy as cp
    h = hashlib.sha256()
    p = run.ocean.pools
    for pool, name in (("state", "layerThickness"), ("state", "normalVelocity"), ("tracers", "activeTracers")):
        h.update(np.ascontiguousarray(cp.asnumpy(p[pool][name])).tobytes())
    for name in ("o2x", "x2o", "r2x_o"):
        h.update(np.ascontiguousarray(cp.asnumpy(run.interval.vector(name))).tobytes())
    h.update(np.ascontiguousarray(cp.asnumpy(atm.pools["sfc_input"]["sst"])).tobytes())
    return h.hexdigest()


def test_snow_and_runoff_reach_the_ocean_and_the_books_close(continent):
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    run, atm = _coupled(continent)
    _run(run, atm, WINDOWS * int(WINDOW_S / ATM_DT))
    assert run.windows == WINDOWS
    assert run.router is not None and run.router.n_sources == int(continent[1].sum())
    x2o = cp.asnumpy(run.interval.vector("x2o"))
    names = list(ha.LISTS["x2o"])
    snow, rofl = x2o[:, names.index("Faxa_snow")], x2o[:, names.index("Foxx_rofl")]
    assert snow.max() > 0.0 and rofl.max() > 0.0 and snow.min() >= 0.0 and rofl.min() >= 0.0
    f = run.ocean.pools["forcing"]
    assert cp.array_equal(f["snowFlux"][: snow.size], cp.asarray(snow))
    assert cp.array_equal(f["riverRunoffFlux"][: rofl.size], cp.asarray(rofl))
    for book in run.books:
        assert book["exchange_exact"], (book["exchange_words_differ"], book["forcing_mismatches"])
        assert book["gate"] in ("change", "content"), book
        assert abs(book["salt_rel_content"]) <= 1.0e-12
        assert book["runoff_land_kg"] > 0.0 and abs(book["runoff_rel"]) <= 1.0e-15, book["runoff_rel"]
    r = run.receipt()
    assert r["runoff"]["sources"] == run.router.n_sources and r["books_worst"]["runoff_rel"] <= 1.0e-15
    digest = _digest(run, atm)
    print(f"x3b continent digest {digest}; last books "
          f"{ {k: run.books[-1][k] for k in ('heat_rel', 'volume_rel', 'runoff_rel', 'gate')} }")
    if os.environ.get("WOOF_GLIBC239_LIBM64") == "1":
        assert digest == PINNED_DIGEST


def test_a_mid_window_restart_with_runoff_continues_word_for_word(continent):
    import pickle
    per = int(WINDOW_S / ATM_DT)
    half = per // 2
    run, atm = _coupled(continent)
    _run(run, atm, 2 * per + half)
    saved = pickle.loads(pickle.dumps(run.restart_state()))
    assert saved["runoff_prev"] is not None
    pools = {k: {n: v.copy() if hasattr(v, "copy") else v for n, v in pool.items()} for k, pool in atm.pools.items()}
    k = atm.k
    _run(run, atm, 2 * per - half)
    straight, books = _digest(run, atm), list(run.books)

    again, atm2 = _coupled(continent)
    atm2.pools, atm2.k = pools, k
    again.restore_state(saved)
    _run(again, atm2, 2 * per - half)
    assert _digest(again, atm2) == straight
    assert again.books == books


def test_an_identity_ocean_with_a_runoff_map_is_refused(monkeypatch):
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.coupled import runoff_map
    run = ha.MpasOceanCoupled({"init": "x", "coupling_seconds": WINDOW_S})
    run.mapper = ha.CopyMapper(4)
    monkeypatch.setattr(runoff_map, "read", lambda path: (np.array([0]), np.array([0]), np.array([1.0])))
    with pytest.raises(ha.MpasOceanRefusal, match="routes land runoff"):
        run._start_runoff({"diag_physics": {}}, 4)
