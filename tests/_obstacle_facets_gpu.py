"""Child-process bodies of tests/test_obstacle_facets.py (device).

Kept out of the test module so its host tests stay outside ``gpu``
(tests/conftest.py marks a whole module whose helpers import cupy).
"""
import dataclasses
from pathlib import Path

import numpy as np

from woof.config import RunConfig


def _les(**overrides):
    values = dict(nx=20, ny=4, nz=20, dx=2.0, dy=2.0, ztop=40.0, dt=0.1,
                  run_seconds=0.0, km_opt=3, bl_pbl_physics=0,
                  sf_sfclay_physics=0, moist=False, mp_physics=0, isfflx=0,
                  time_step_sound=40, mix_isotropic=1, c_s=0.18)
    values.update(overrides)
    return RunConfig(**values)


_FACETS = dict(obstacle_heat_opt=2, obstacle_wall_temperature=305.0,
               obstacle_roof_temperature=315.0,
               obstacle_indoor_temperature=295.0)


def _slab():
    """Conduction against the analytic slab, and the slab's own budget."""
    from woof.core.obstacle_facets import MATERIALS, slab_probe

    m = MATERIALS["concrete"]
    D, k, C, Q = m.thickness, m.conductivity, m.heat_capacity, 100.0
    alpha = k / C
    # The nodes hold the heat of the trapezoid rule, so each case compares
    # the profile about its trapezoid mean and that mean's warming apart.
    def mean(t):
        w = np.ones(t.shape[-1])
        w[0] = w[-1] = 0.5
        return (t * w).sum(axis=-1) / w.sum()

    def errors(got, want, t):
        shape = np.abs((got - mean(got)) - (want - mean(want))).max()
        warming = abs(mean(got) - (290.0 + Q * t / (C * D)))
        return shape, warming

    # (1) Four layers, constant flux in, insulated inside: long after the
    # transient (exp(-pi^2 alpha t / D^2) < 1e-10) the slab warms at
    # Q / (C D) with the profile (Q D / k)(1/3 - x/D + x^2 / (2 D^2)), a
    # quadratic in x, which the scheme's nodes hold exactly.
    dt, steps = 600.0, 600
    t = dt * steps
    out = slab_probe(nodes=5, steps=steps, dt=dt, t_start=290.0, thickness=D,
                     conductivity=k, heat_capacity=C, q_sw=Q)
    x = np.linspace(0.0, D, 5)
    want = Q * D / k * (1 / 3 - x / D + x * x / (2 * D * D))
    err, warm = errors(out["temperature"][0], want, t)
    assert err < 2e-3 and warm < 2e-3, (out["temperature"][0], err, warm)
    # (2) Forty layers in the transient, against the Fourier series of the
    # same problem.
    dt, steps = 5.0, 4000
    t = dt * steps
    out40 = slab_probe(nodes=41, steps=steps, dt=dt, t_start=290.0,
                       thickness=D, conductivity=k, heat_capacity=C, q_sw=Q)
    x = np.linspace(0.0, D, 41)
    n = np.arange(1, 400)[:, None]
    series = (2 * Q * D / (k * np.pi ** 2) * (np.exp(-(n * np.pi) ** 2 * alpha * t / D ** 2)
              / n ** 2 * np.cos(n * np.pi * x / D))).sum(axis=0)
    want = Q * D / k * (1 / 3 - x / D + x * x / (2 * D * D)) - series
    err40, warm40 = errors(out40["temperature"][0], want, t)
    assert err40 < 2e-2 and warm40 < 2e-3, (err40, warm40)
    # (3) Every term on (indoor exchange, linearised emission, an air-side
    # flux): the slab stores what its two surfaces take, step by step.
    rng = np.random.default_rng(3)
    nf = 64
    budget = slab_probe(
        nodes=5, steps=50, dt=0.5, t_start=rng.uniform(280.0, 320.0, (nf, 5)),
        thickness=D, conductivity=k, heat_capacity=C,
        q_sw=rng.uniform(0.0, 600.0, nf), h_in=7.7, t_in=295.0,
        hflux=rng.uniform(-80.0, 80.0, nf), emissivity=0.9,
        lw_in=rng.uniform(250.0, 420.0, nf), lw_on=True)
    taken = 0.5 * (budget["q_surf"] + budget["q_inside"])
    rel = np.abs(budget["storage"] - taken).max() / np.abs(taken).max()
    assert rel < 1e-4, rel
    print("SLAB", f"{err:.2e}", f"{warm:.2e}", f"{err40:.2e}", f"{warm40:.2e}",
          f"{rel:.2e}")


def _canyon():
    """The heated canyon: the air gains what the facets give up."""
    from woof.verify.cases import obstacle_canyon as oc

    m = oc.run_facets(minutes=1.0, heat="leeward", delta_t=10.0)
    print(m)
    assert not m["nan"]
    # The air's side closes as obstacle_heat_opt = 1's does (the porous
    # faces' advection and the start's adjustment hold the rest); the slabs'
    # own budget closes to rounding.
    assert abs(m["budget_closure"] - 1.0) < 2e-2, m
    assert abs(m["exchange_closure"] - 1.0) < 2e-2, m
    assert abs(m["facet_closure"] - 1.0) < 1e-4, m
    assert 20.0 < m["wall_flux_w_m2"] < 250.0, m
    assert m["skin_drop_k"] > 0.0, m
    print("CANYON", m["budget_closure"], m["facet_closure"],
          m["exchange_closure"], m["wall_flux_w_m2"], m["skin_drop_k"])


def _identity():
    """obstacle_heat_opt = 2 with no buildings steps the words of the run
    with the obstacles off."""
    import cupy as cp

    from woof.core.dycore import run_steps
    from woof.static.buildings import CartesianGrid, aggregate, block_raster
    from woof.verify.cases.obstacle_canyon import build

    off = _les()
    on = dataclasses.replace(off, obstacle_opt=1, obstacle_file="unused.nc",
                             **_FACETS)
    empty = aggregate([block_raster(on.nx, on.ny, on.dx, on.dy, [])],
                      CartesianGrid(on.nx, on.ny, on.dx, on.dy))
    words = []
    for cfg, morph in ((off, None), (on, empty)):
        state = build(cfg, morph)
        state.u += cp.float32(0.3)
        run_steps(state, cfg, n=5)
        words.append({n: cp.asnumpy(getattr(state, n)).view(np.uint32)
                      for n in ("u", "v", "w", "thp", "php", "mup")})
    for name in words[0]:
        assert np.array_equal(words[0][name], words[1][name]), name
    print("IDENTICAL")


def _restart(tmp):
    """A checkpoint of a facet run continues to the words of the unbroken
    run, its records keyed by face gather from a two-rank split to the same
    bytes, and records of other faces refuse."""
    import cupy as cp

    from woof.core import obstacle_facets, obstacles
    from woof.core.dycore import run_steps
    from woof.io import restart
    from woof.static.buildings import (CartesianGrid, aggregate,
                                       block_raster, write_product)
    from woof.verify.cases.obstacle_canyon import build

    tmp = Path(tmp)
    product = tmp / "buildings.nc"
    off = _les()
    cfg = dataclasses.replace(off, obstacle_opt=1, obstacle_file=str(product),
                              **_FACETS)
    write_product(product, aggregate(
        [block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy,
                      [(20.0, 30.0, 0.0, 4.0, 10.0), (6.0, 10.0, 4.0, 8.0, 5.0)])],
        CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy)))

    def fresh():
        state = build(off)
        rng = np.random.default_rng(5)
        for name in ("u", "v", "w"):
            field = getattr(state, name)
            field += cp.asarray(0.5 * rng.standard_normal(field.shape),
                                dtype=cp.float32)
        return state

    def words(state):
        out = {name: cp.asnumpy(getattr(state, name)).view(np.uint32)
               for name in ("u", "v", "w", "thp", "php", "mup", "p")}
        for name, value in state._obstacle_facets.records().items():
            out["facets/" + name] = value.view(np.uint8)
        return out

    whole = fresh()
    obstacles.attach(whole, cfg)
    assert whole._obstacle_facets.count
    run_steps(whole, cfg, n=6)
    path = restart.write_restart(tmp / "facets.npz", whole, cfg)
    records = whole._obstacle_facets.records()
    run_steps(whole, cfg, n=6)
    resumed = fresh()
    restart.restore_restart(path, resumed, cfg)
    run_steps(resumed, cfg, n=6)
    a, b = words(whole), words(resumed)
    for name in a:
        assert np.array_equal(a[name], b[name]), name
    # Rank independence: the records of two column windows (each holding a
    # halo column of the other) gather to the one-rank records' bytes.
    nx, ny = cfg.nx, cfg.ny
    i = (records["key"] // obstacle_facets.SLOTS) % nx
    halves = [i < nx // 2 + 1, i >= nx // 2 - 1]
    parts = [{name: value[m] for name, value in records.items()} for m in halves]
    gathered = obstacle_facets.gather(parts)
    for name in records:
        assert np.array_equal(gathered[name].view(np.uint8),
                              records[name].view(np.uint8)), name
    # Records of other faces refuse by name.
    moved = dict(records, key=records["key"] + obstacle_facets.SLOTS)
    try:
        resumed._obstacle_facets.install(moved)
    except RuntimeError as exc:
        assert "facets" in str(exc), exc
    else:
        raise AssertionError("records of other faces installed")
    print("RESTARTED", int(records["key"].size))


def _geometry(blocks, *, nx, ny, nz, dx=2.0, ztop=None, periodic=(False, False)):
    """Facets of ``blocks`` on a flat grid with the ray geometry attached."""
    from woof.core import obstacle_facets as of
    from woof.core.obstacles import _solid_cells, build_heat_cells
    from woof.static.buildings import CartesianGrid, aggregate, block_raster

    ztop = ztop or nz * dx
    cfg = _les(nx=nx, ny=ny, nz=nz, dx=dx, dy=dx, ztop=ztop, obstacle_opt=1,
               obstacle_file="unused.nc", **_FACETS)
    morph = aggregate([block_raster(nx, ny, dx, dx, blocks)],
                      CartesianGrid(nx, ny, dx, dx))
    z_w = np.broadcast_to(np.linspace(0.0, ztop, nz + 1)[:, None, None],
                          (nz + 1, ny, nx)).copy()
    cells = build_heat_cells(morph, z_w, cfg, periodic_x=periodic[0],
                             periodic_y=periodic[1])
    _, solid, _ = _solid_cells(morph, z_w, cfg, 0)
    facets = of.build(cells, cfg, (nz, ny, nx)).upload()
    of.attach_geometry(facets, cells, cfg, z_w, solid, periodic_x=periodic[0],
                       periodic_y=periodic[1])
    return cfg, facets


def _box_hit(o, d, box):
    """Whether the ray o + t d (t > 0) meets the axis-aligned box (lo, hi)."""
    lo, hi = box
    if np.all(o > lo) and np.all(o < hi):
        return False        # the facet's own (convex) block: never re-entered
    t0, t1 = 0.0, np.inf
    for a in range(3):
        if abs(d[a]) < 1e-12:
            if not lo[a] < o[a] < hi[a]:
                return False
            continue
        ta, tb = sorted(((lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]))
        t0, t1 = max(t0, ta), min(t1, tb)
    return t0 < t1


def _views():
    """View factors against the analytic ones: an isolated cube's roof sees
    only sky, its walls half sky and half ground; a 2-D canyon wall at
    height z sees the sky 0.5 (1 - a / sqrt(a^2 + W^2)) (a = H - z) and the
    floor 0.5 (1 - z / sqrt(z^2 + W^2))."""
    from woof.core import obstacle_facets as of

    _, cube = _geometry([(56.0, 72.0, 56.0, 72.0, 8.0)], nx=64, ny=64, nz=10)
    roof = cube.slot == 4
    assert np.all(cube.f_sky[roof] == 1.0), cube.f_sky[roof]
    wall = ~roof
    err_cube = max(np.abs(cube.f_sky[wall] - 0.5).max(),
                   np.abs(cube.f_ground[wall] - 0.5).max())
    assert err_cube < 1e-6, err_cube
    # Canyon: W = 20 m street, 20 m buildings, H = 20 m; periodic in x and y.
    cfg, canyon = _geometry([(20.0, 40.0, 0.0, 8.0, 20.0)], nx=20, ny=4,
                            nz=20, periodic=(True, True))
    k = canyon.origin[:, 2]
    walls = canyon.slot < 2
    a = 20.0 - k[walls]
    z = k[walls]
    sky = 0.5 * (1 - a / np.sqrt(a * a + 400.0))
    ground = 0.5 * (1 - z / np.sqrt(z * z + 400.0))
    err_sky = np.abs(canyon.f_sky[walls] - sky).max()
    err_ground = np.abs(canyon.f_ground[walls] - ground).max()
    assert err_sky < 0.03 and err_ground < 0.03, (err_sky, err_ground)
    print("VIEWS", f"{err_cube:.3f}", f"{err_sky:.3f}", f"{err_ground:.3f}")


def _shadows():
    """Lit facets against exact ray-box intersections: a cube shading a
    taller block's wall, three suns; and the absorbed shortwave."""
    from woof.core import obstacle_facets as of

    boxes = [((20.0, 20.0, 0.0), (32.0, 32.0, 12.0)),
             ((44.0, 14.0, 0.0), (56.0, 40.0, 20.0))]
    blocks = [(lo[0], hi[0], lo[1], hi[1], hi[2]) for lo, hi in boxes]
    cfg, facets = _geometry(blocks, nx=40, ny=28, nz=14, dx=2.0)

    class _State:
        p = np.zeros((14, 28, 40))
    checked = 0
    for elev, azim in ((30.0, 0.0), (20.0, 25.0), (25.0, -20.0)):
        e, a = np.deg2rad(elev), np.deg2rad(azim)
        # From the -x side (the sun over the low cube), turned by azim.
        sun = np.array([-np.cos(e) * np.cos(a), -np.cos(e) * np.sin(a), np.sin(e)])
        facets.sun_override = dict(direction=sun, direct_horizontal=500.0,
                                   diffuse=100.0, ground_albedo=0.2)
        facets.sun_period = None
        of.update_sun(_State, cfg, facets)
        lit = np.asarray(facets.lit.get(), bool)
        cosi = of.NORMALS[facets.slot] @ sun
        ds = facets.rays["ds"]
        want, sure = np.zeros(facets.count, bool), np.ones(facets.count, bool)
        for f in range(facets.count):
            o = facets.origin[f].astype(np.float64)
            if cosi[f] <= 0:
                continue
            hits = [[_box_hit(o, sun, (np.asarray(lo) + g, np.asarray(hi) - g))
                     for lo, hi in boxes] for g in (-2 * ds, 0.0, 2 * ds)]
            want[f] = not any(hits[1])
            sure[f] = any(hits[0]) == any(hits[1]) == any(hits[2])
        assert sure.mean() > 0.85, sure.mean()
        bad = np.flatnonzero(sure & (lit != want))
        assert bad.size == 0, (elev, azim, bad[:10], facets.origin[bad[:10]])
        assert (want & sure).any() and (~want & sure & (cosi > 0)).any()
        checked += int(sure.sum())
        q = facets.device["q_sw"].get().astype(np.float64)
        dni = 500.0 / sun[2]
        expect = (1 - facets.albedo) * (dni * np.maximum(cosi, 0) * lit
                                        + 100.0 * facets.f_sky
                                        + 0.2 * 600.0 * facets.f_ground)
        assert np.allclose(q, expect, rtol=2e-5, atol=1e-3), np.abs(q - expect).max()
    print("SHADOWS", checked)


def _driver_sun():
    """The physics driver's road: WRF's sun at the centre column, SWDDIR and
    SWDDIF per column, once per radiation period."""
    from datetime import datetime
    from types import SimpleNamespace

    import cupy as cp

    from woof.core import obstacle_facets as of

    cfg, facets = _geometry([(20.0, 28.0, 20.0, 28.0, 8.0)], nx=24, ny=24, nz=8)
    ny, nx = 24, 24
    lat = np.full(ny * nx, 55.95, np.float32)
    lon = np.full(ny * nx, -3.19, np.float32)
    fields = dict(swddir=cp.full((ny, nx), 400.0, cp.float32),
                  swddif=cp.full((ny, nx), 150.0, cp.float32),
                  albedo=cp.full((ny, nx), 0.15, cp.float32),
                  swdown=cp.full((ny, nx), 550.0, cp.float32))
    driver = SimpleNamespace(
        obstacle_sun_geography=(datetime(2026, 6, 21, 12, 0), lat, lon,
                                (ny // 2) * nx + nx // 2),
        ra_sw_physics=1, radt_seconds=600.0, fields=fields)
    state = SimpleNamespace(physics=driver, elapsed_seconds=4 * 3600.0 + 30.0,
                            p=np.zeros((8, ny, nx)),
                            sina=cp.zeros((ny, nx), cp.float32),
                            cosa=cp.ones((ny, nx), cp.float32))
    of.update_sun(state, cfg, facets)
    assert facets.sun_period == 24 * 600.0
    q = facets.device["q_sw"].get().astype(np.float64)
    roof = facets.slot == 4
    # 16:05 UTC in Edinburgh at the solstice: the sun is in the south-west,
    # so the west (x-) and south (y-) walls of the block's air cells, whose
    # normals point -x and -y, take the beam, the others only sky light.
    lit = np.asarray(facets.lit.get(), bool)
    assert lit[facets.slot == 1].all() and lit[facets.slot == 3].all()
    assert not lit[facets.slot == 0].any() and not lit[facets.slot == 2].any()
    want_roof = (1 - facets.albedo[roof]) * (400.0 + 150.0)
    assert np.allclose(q[roof], want_roof, rtol=1e-5), (q[roof], want_roof)
    fields["swddir"][...] = 0.0
    of.update_sun(state, cfg, facets)          # same period: held
    assert np.array_equal(facets.device["q_sw"].get().astype(np.float64), q)
    print("DRIVER", f"{q[roof].mean():.1f}")


def _canyon_sun():
    """The heated canyon in the sun: the slabs store what their surfaces
    take, the air gains what the facets give up, and the sunlit wall warms
    against the shaded one."""
    from woof.verify.cases import obstacle_canyon as oc

    sun = dict(direction=(-np.cos(np.deg2rad(40.0)), 0.0, np.sin(np.deg2rad(40.0))),
               direct_horizontal=500.0, diffuse=100.0, ground_albedo=0.2)
    m = oc.run_facets(minutes=1.0, heat="leeward", delta_t=0.0, sun=sun)
    print(m)
    assert not m["nan"]
    assert abs(m["facet_closure"] - 1.0) < 1e-4, m
    assert m["absorbed_sw_j"] > 0.0 and 0.0 < m["lit_fraction"] < 1.0, m
    print("SUNCANYON", m["facet_closure"], m["budget_closure"], m["absorbed_sw_j"],
          m["lit_fraction"])


def _longwave():
    """Radiative equilibrium of an insulated slab seeing sky and ground over
    a share v of its hemisphere: T = (L / (sigma v))^(1/4); and each facet's
    incoming longwave through its view factors, prescribed and from the
    driver's GLW, TSK and EMISS."""
    from types import SimpleNamespace

    import cupy as cp

    from woof.core import obstacle_facets as of
    from woof.core.obstacle_facets import MATERIALS, slab_probe

    m = MATERIALS["brick"]
    L, v = 350.0, 0.6
    out = slab_probe(nodes=5, steps=4000, dt=600.0, t_start=300.0,
                     thickness=m.thickness, conductivity=m.conductivity,
                     heat_capacity=m.heat_capacity, q_sw=0.0, emissivity=0.9,
                     lw_in=L, lw_view=v, lw_on=True)
    t_eq = (L / (of.SIGMA * v)) ** 0.25
    err = np.abs(out["temperature"] - t_eq).max()
    assert err < 1e-3, (out["temperature"], t_eq)
    cfg, facets = _geometry([(20.0, 40.0, 0.0, 8.0, 20.0)], nx=20, ny=4,
                            nz=20, periodic=(True, True))
    facets.lw_override = dict(sky=320.0, ground_temperature=295.0,
                              ground_emissivity=0.95)
    assert of.update_longwave(None, facets)
    got = facets.device["lw_in"].get().astype(np.float64)
    ground = 0.95 * of.SIGMA * 295.0 ** 4 + 0.05 * 320.0
    want = facets.f_sky * 320.0 + facets.f_ground * ground
    assert np.allclose(got, want, rtol=2e-6), np.abs(got - want).max()
    roof = facets.slot == 4
    assert np.allclose(got[roof], 320.0, rtol=1e-6)
    # The driver's fields at each facet's column.
    ny, nx = 4, 20
    tsk = cp.asarray(np.linspace(290.0, 300.0, ny * nx).reshape(ny, nx), cp.float32)
    driver = SimpleNamespace(ra_lw_physics=1, fields=dict(
        glw=cp.full((ny, nx), 330.0, cp.float32), tsk=tsk,
        emiss=cp.full((ny, nx), 0.9, cp.float32)))
    facets.lw_override = None
    assert of.update_longwave(SimpleNamespace(physics=driver), facets)
    got = facets.device["lw_in"].get().astype(np.float64)
    tg = tsk.get().ravel()[facets.column].astype(np.float64)
    want = facets.f_sky * 330.0 + facets.f_ground * (0.9 * of.SIGMA * tg ** 4 + 0.1 * 330.0)
    assert np.allclose(got, want, rtol=2e-6), np.abs(got - want).max()
    driver.ra_lw_physics = 0
    assert not of.update_longwave(SimpleNamespace(physics=driver), facets)
    print("LONGWAVE", f"{err:.2e}", f"{t_eq:.2f}")


def _canyon_radiation():
    """The canyon under sun and sky: the slabs store what their surfaces
    take, longwave and shortwave included."""
    from woof.verify.cases import obstacle_canyon as oc

    sun = dict(direction=(-np.cos(np.deg2rad(40.0)), 0.0, np.sin(np.deg2rad(40.0))),
               direct_horizontal=500.0, diffuse=100.0, ground_albedo=0.2)
    lw = dict(sky=330.0, ground_temperature=305.0, ground_emissivity=0.95)
    m = oc.run_facets(minutes=1.0, heat="leeward", delta_t=10.0, sun=sun,
                      longwave=lw)
    print(m)
    assert not m["nan"]
    assert abs(m["facet_closure"] - 1.0) < 1e-4, m
    assert abs(m["budget_closure"] - 1.0) < 2e-2, m
    print("RADCANYON", m["facet_closure"], m["budget_closure"])
