"""Shortwave and longwave on the hex facets (woof.hex.facet_radiation).

Device, on the obstacle test sphere: every facet's view-factor rays and
sun rays, marched by the kernel over the Voronoi cells, against the same
rays marched on the host in float64 with the exact nearest cell (argmax of
the centre's dot product over every cell); an isolated column's roof sees
only sky; the absorbed shortwave and the incoming longwave follow their
formulas; under a prescribed sun and sky the slabs still store what their
surfaces take; the held shortwave rides the facet records.  Under each
numerics mode in child processes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _numerics_child  # noqa: E402
from test_hex_obstacle_facets import FACETS  # noqa: E402
from test_hex_obstacle_heat import _column  # noqa: E402

SUN = dict(direction=None, direct_horizontal=500.0, diffuse=120.0, ground_albedo=0.2)
SKY = dict(sky=330.0, ground_temperature=300.0, ground_emissivity=0.95)


def _cp():
    return pytest.importorskip("cupy")


def _two_columns(mesh, first=7, height=20.0, second_height=12.0):
    morph = _column(mesh, first, height)
    a = mesh.arrays
    neigh = [int(n) for n in np.asarray(a["cellsOnCell"])[first] if n >= 0]
    # A lower column two cells away, so one shades the other.
    second = next(int(n) for n in np.asarray(a["cellsOnCell"])[neigh[0]]
                  if n >= 0 and n != first and n not in neigh)
    morph.lambda_p[0, second] = morph.lambda_b[0, second] = 1.0
    morph.mean_height[0, second] = second_height
    morph.bldg_hist[0, 0, second] = 1.0
    morph.bldg_hbin[0, 0, second] = second_height
    return morph, second


def _driver(product="column"):
    from woof.hex import obstacles
    from woof.verify.cases import hex_obstacles as case
    mesh, driver, frames = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
    morph = _column(mesh, 7, 20.0) if product == "column" else _two_columns(mesh)[0]
    settings = obstacles.ObstacleSettings(**FACETS)
    obstacles.attach(driver, settings, morph, ray_mesh=mesh)
    return mesh, driver, frames


def _reference(mesh, rays, origin, dirs, start):
    """Host float64 march of rays (n, 3) from origins (n, 3) (absolute)."""
    a = mesh.arrays
    xyz = np.stack([np.asarray(a[n], np.float64) for n in ("xCell", "yCell", "zCell")], axis=-1)
    unit = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    zw = np.asarray(rays.zw.get(), np.float64)
    solid = np.asarray(rays.solid.get()) > 0
    code = np.full(origin.shape[0], -1)
    alive = np.ones(origin.shape[0], bool)
    for s in range(1, rays.max_steps + 1):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        p = origin[idx] + s * rays.ds * dirs[idx]
        h = np.linalg.norm(p, axis=1) - rays.radius
        ground = h < 0
        sky = h >= rays.ztop
        c = np.argmax((p / np.linalg.norm(p, axis=1, keepdims=True)) @ unit.T, axis=1)
        k = np.clip((zw[:, c] <= h[None]).sum(axis=0) - 1, 0, zw.shape[0] - 2)
        hit = solid[k, c] & ~ground & ~sky
        code[idx[ground]] = 1
        code[idx[sky & ~ground]] = 0
        code[idx[hit]] = 2
        alive[idx[ground | sky | hit]] = False
    fall = (dirs * (origin / np.linalg.norm(origin, axis=1, keepdims=True))).sum(axis=1) < 0
    code[code < 0] = np.where(fall[code < 0], 1, 0)
    return code


def test_view_factor_rays_match_a_float64_march():
    cp = _cp()
    from woof.core import obstacle_facets as of
    from woof.hex import facet_radiation as fr

    mesh, driver, _ = _driver("two")
    heat = driver.obstacles.heat
    facets, rays = heat.facets, heat.rays
    assert np.all((facets.f_sky >= 0) & (facets.f_sky + facets.f_ground <= 1.0))
    code = fr.cast(cp, facets, rays, rings=4, azimuths=8)
    # The same directions on the host (the kernel's formula, float64).
    frame = np.asarray(rays.frame.get(), np.float64)
    n, t1 = frame[:, :3], frame[:, 3:]
    t2 = np.cross(n, t1)
    r = (np.arange(4) + 0.5) / 4
    phi = (np.arange(8) + 0.5) * 2 * np.pi / 8
    st, ct = np.sqrt(r)[:, None], np.sqrt(1 - r)[:, None]
    dirs = (ct[None, :, :, None] * n[:, None, None, :]
            + st[None, :, :, None] * (np.cos(phi)[None, None, :, None] * t1[:, None, None, :]
                                      + np.sin(phi)[None, None, :, None] * t2[:, None, None, :]))
    dirs = dirs.reshape(facets.count, -1, 3)
    x0 = rays.radius * np.asarray(rays.up, np.float64)
    origin = np.asarray(rays.origin.get(), np.float64) + x0
    want = _reference(mesh, rays, np.repeat(origin, dirs.shape[1], axis=0),
                      dirs.reshape(-1, 3), None).reshape(code.shape)
    agree = float((want == code).mean())
    assert agree > 0.99, agree
    assert (code == 2).any() and (code == 0).any()
    # An isolated roof sees only sky (no column stands above it).
    _, lone, _ = _driver("column")
    lone_facets = lone.obstacles.heat.facets
    top = lone_facets.slot == lone.obstacles.heat.nslot - 1
    assert np.all(lone_facets.f_sky[top] == 1.0)
    print("MESHRAYS", agree)


def test_shadows_and_the_absorbed_shortwave():
    cp = _cp()
    from woof.hex import facet_radiation as fr

    mesh, driver, _ = _driver("two")
    heat = driver.obstacles.heat
    facets, rays = heat.facets, heat.rays
    up = np.asarray(rays.up, np.float64)
    east = rays.east[7]
    agree_all = []
    for elev, az in ((25.0, 0.0), (35.0, 120.0), (15.0, 240.0)):
        e, a = np.deg2rad(elev), np.deg2rad(az)
        north = np.cross(up, east)
        sun = np.cos(e) * (np.cos(a) * east + np.sin(a) * north) + np.sin(e) * up
        facets.sun_override = dict(SUN, direction=sun)
        facets.sun_period = None
        fr.update(cp, facets, rays, None)
        lit = np.asarray(facets.lit.get(), bool)
        frame = np.asarray(rays.frame.get(), np.float64)
        cosi = frame[:, :3] @ sun
        x0 = rays.radius * up
        origin = np.asarray(rays.origin.get(), np.float64) + x0
        want = _reference(mesh, rays, origin, np.broadcast_to(sun, origin.shape), None) == 0
        want &= cosi > 0
        agree_all.append(float((want == lit).mean()))
        q = np.asarray(facets.device["q_sw"].get(), np.float64)
        col = np.asarray(facets.column)
        ucol = np.asarray(rays.up_cell.get(), np.float64)[col]
        cz = ucol @ sun
        expect = (1 - facets.albedo) * (500.0 / cz * np.maximum(cosi, 0) * lit
                                        + 120.0 * facets.f_sky + 0.2 * 620.0 * facets.f_ground)
        assert np.allclose(q, expect, rtol=5e-5, atol=1e-2), np.abs(q - expect).max()
    assert min(agree_all) > 0.98, agree_all
    print("MESHSUN", agree_all)


def test_longwave_and_the_slab_budget_under_sun_and_sky():
    cp = _cp()
    from woof.core import obstacle_facets as of
    from woof.hex import facet_radiation as fr, obstacles

    mesh, driver, _ = _driver("two")
    heat = driver.obstacles.heat
    facets = heat.facets
    facets.sun_override = dict(SUN, direction=np.asarray(heat.rays.up) * 0.8
                               + 0.6 * heat.rays.east[7])
    facets.lw_override = SKY
    assert fr.update(cp, facets, heat.rays, None)
    got = np.asarray(facets.device["lw_in"].get(), np.float64)
    ground = 0.95 * of.SIGMA * 300.0 ** 4 + 0.05 * 330.0
    want = facets.f_sky * 330.0 + facets.f_ground * ground
    assert np.allclose(got, want, rtol=2e-6)
    before = np.asarray(facets.device["t_hi"].get(), np.float64) + np.asarray(facets.device["t_lo"].get())
    taken = []
    step = of.step

    def recorded(f, dt, *, lw_on):
        step(f, dt, lw_on=lw_on)
        taken.append((dt, (np.asarray(f.device["q_surf"].get(), np.float64)
                           + np.asarray(f.device["q_inside"].get())), lw_on))
    of.step = recorded
    try:
        for _ in range(4):
            driver.atmosphere = driver.step_device().atmosphere
    finally:
        of.step = step
    assert taken and all(lw for _, _, lw in taken)
    after = np.asarray(facets.device["t_hi"].get(), np.float64) + np.asarray(facets.device["t_lo"].get())
    w = np.ones(of.NODES)
    w[0] = w[-1] = 0.5
    h = facets.thickness.astype(np.float64) / (of.NODES - 1)
    stored = facets.heat_capacity * h * ((after - before) @ w)
    flux = sum(dt * q for dt, q, _ in taken)
    rel = np.abs(stored - flux).max() / np.abs(flux).max()
    assert rel < 1e-4, rel
    records = obstacles.checkpoint_facets(driver)
    assert "q_sw" in records and np.array_equal(records["q_sw"],
                                                np.asarray(facets.device["q_sw"].get()))
    print("MESHBUDGET", rel)


def test_the_seam_drivers_fields_drive_the_facets():
    """The WOOF-physics seam's PhysicsDriver road: SWDDIR, SWDDIF, ALBEDO
    at each radiation call (held between calls), GLW, TSK, EMISS every step,
    all on the seam's (1, ncol) columns."""
    cp = _cp()
    from datetime import datetime
    from types import SimpleNamespace

    from woof.core import obstacle_facets as of
    from woof.hex import facet_radiation as fr

    mesh, driver, _ = _driver("column")
    heat = driver.obstacles.heat
    facets, rays = heat.facets, heat.rays
    nc = rays.ncells
    lat = np.degrees(np.asarray(mesh.arrays["latCell"], np.float64))
    lon = np.degrees(np.asarray(mesh.arrays["lonCell"], np.float64))
    fields = dict(swddir=cp.full((1, nc), 400.0, cp.float32), swddif=cp.full((1, nc), 150.0, cp.float32),
                  albedo=cp.full((1, nc), 0.15, cp.float32), glw=cp.full((1, nc), 340.0, cp.float32),
                  tsk=cp.asarray(np.linspace(290.0, 300.0, nc).reshape(1, nc), cp.float32),
                  emiss=cp.full((1, nc), 0.9, cp.float32))
    physics = SimpleNamespace(fields=fields, ra_sw_physics=1, ra_lw_physics=1, radt_seconds=600.0,
                              obstacle_sun_geography=(datetime(2026, 6, 21, 12), lat, lon),
                              obstacle_sun_call=600.0)
    assert fr.update(cp, facets, rays, physics)
    assert facets.sun_period == 600.0
    q = np.asarray(facets.device["q_sw"].get(), np.float64)
    assert q.max() > 0
    held = q.copy()
    fields["swddir"][...] = 0.0
    fr.update(cp, facets, rays, physics)          # the same call: held
    assert np.array_equal(np.asarray(facets.device["q_sw"].get(), np.float64), held)
    tg = fields["tsk"].get().ravel()[np.asarray(facets.column)].astype(np.float64)
    want = facets.f_sky * 340.0 + facets.f_ground * (0.9 * of.SIGMA * tg ** 4 + 0.1 * 340.0)
    assert np.allclose(np.asarray(facets.device["lw_in"].get(), np.float64), want, rtol=2e-6)
    physics.ra_lw_physics = 0
    assert not fr.update(cp, facets, rays, physics)
    print("SEAMDRIVER", float(q.max()))


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_facet_radiation_holds_under_each_numerics(numerics, exact):
    _cp()
    if exact == "1":
        pytest.skip("exact mode refuses obstacle_heat_opt = 2")
    _numerics_child.run(__file__, ["test_view_factor_rays_match_a_float64_march",
                                   "test_shadows_and_the_absorbed_shortwave",
                                   "test_longwave_and_the_slab_budget_under_sun_and_sky",
                                   "test_the_seam_drivers_fields_drive_the_facets"],
                        numerics, exact)
