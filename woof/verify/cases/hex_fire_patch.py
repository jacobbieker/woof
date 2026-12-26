"""Hex fire patch (``woof.hex.fire_patch``) on a flat idealised case, and its WRF-route twin.

The hex route has no planar periodic mesh, so, as the hex obstacle cases do
(:mod:`woof.verify.cases.hex_obstacles`), the domain is a small sphere: an
icosahedral Voronoi mesh, flat ground, isothermal air in a solid-body wind of
``hex_obstacles.U_REF`` (5 m/s) from the west, the frame rotating so the wind is
balanced.  The fire patch lies on the equator at longitude 0, where the wind is
5 m/s to within ``1 - cos(patch half-width / R)``.

The WRF-route twin is an ARW domain whose SFIRE grid is the patch's fire grid
(same shape, spacing, fuel and ignition, ``sr = dx / dx_f``), in a uniform wind
scaled so that its fire-grid wind equals the hex patch's at the first step.
"""
from __future__ import annotations

import copy
import functools

import numpy as np

from woof.verify.cases.hex_obstacles import sphere_mesh as _obstacle_sphere_mesh

#: Default case: level-5 mesh (10242 cells) on a sphere whose cell spacing is 50-140 m.
LEVEL = 5
RADIUS = 2650.0
NZ = 40
ZTOP = 1200.0
DT = 1.0
SUB_STEPS = 8
#: The ARW twin's step (its 80 m cells, physics off, are unstable under the plume at 1 s; WRF's
#: ideal fire cases step at 0.5 s too).
TWIN_DT = 0.5
#: Fire grid: 40 x 40 cells of 10 m (400 m a side), short grass, one line ignited across the wind.
FIRE_SHAPE = (40, 40)
FIRE_DX = 10.0
FIRE = dict(fire_fuel_read=0, fire_fuel_cat=1, fire_num_ignitions=1,
            fire_ignition_start_x1=100.0, fire_ignition_start_y1=120.0,
            fire_ignition_end_x1=100.0, fire_ignition_end_y1=280.0,
            fire_ignition_radius1=20.0, fire_ignition_start_time1=2.0,
            fire_ignition_end_time1=2.0, fire_ignition_ros1=0.05, fire_boundary_guard=2)


def settings(**fire):
    from woof.hex.fire_patch import FirePatchSettings
    return FirePatchSettings(centre_lat_deg=0.0, centre_lon_deg=0.0, nx=FIRE_SHAPE[1], ny=FIRE_SHAPE[0],
                             dx=FIRE_DX, dy=FIRE_DX, z0=0.1, fire={**FIRE, **fire})


@functools.lru_cache(maxsize=2)
def _sphere(level, radius):
    return _obstacle_sphere_mesh(level, radius=radius)


def sphere_mesh(level=LEVEL, zoom=1.0, radius=RADIUS):
    """The hex obstacle cases' sphere mesh, built once per process (a level-5 build takes most of
    a minute on the host) and copied for each case."""
    if zoom != 1.0:
        raise ValueError("the fire patch case is on the uniform mesh")
    return copy.deepcopy(_sphere(int(level), float(radius)))


def build(*, level=LEVEL, radius=RADIUS, nz=NZ, ztop=ZTOP, dt=DT, sub_steps=SUB_STEPS,
          patch=True, kernel_cache=None, **fire):
    """``(mesh, driver, receipt)``: the hex case, with the fire patch attached unless ``patch`` is
    False (``receipt`` is then None).  Scalar row 0 carries the water (zero at the start); with
    ``fire_smoke = True`` a second row, 1, carries the smoke (zero at the start).

    The transport is MPAS's monotonic one (``config_monotonic = true``, its default): the rows take the
    fire's water and smoke, and with the unlimited scheme the post-transport negative clamp would add back
    every undershoot beside the plume (a row's mass then grows, +45 % qv and +60 % smoke after 150 s)."""
    from woof.hex import fire_patch
    from woof.verify.cases import hex_obstacles

    original = hex_obstacles.sphere_mesh
    hex_obstacles.sphere_mesh = sphere_mesh
    try:
        mesh, driver, _ = hex_obstacles.build(level, nz=nz, ztop=ztop, dt=dt, sub_steps=sub_steps,
                                              radius=radius, kernel_cache=kernel_cache,
                                              n_scalars=2 if fire.get("fire_smoke") else 1, monotonic=True)
    finally:
        hex_obstacles.sphere_mesh = original
    receipt = None
    if patch:
        receipt = fire_patch.attach(driver, mesh, settings(**fire), qv_index=0,
                                    smoke_index=1 if fire.get("fire_smoke") else None)
    if fire.get("fire_smoke"):
        # The dycore-only lane counts every carried row as water loading the air (MPAS's physics-off moist
        # group); the smoke row is a passive tracer, as the suite route's chemistry rows are: row 0 alone loads.
        step = driver._step_device_v841
        driver._step_device_v841 = functools.partial(step, physics_mass_loading_count=1)
    return mesh, driver, receipt


def run_hex(steps, **kwargs):
    """Run ``steps`` steps; returns the driver and per-step fire diagnostics."""
    mesh, driver, receipt = build(**kwargs)
    cp = driver.cp
    patch = getattr(driver, "fire_patch", None)
    history = []
    for _ in range(int(steps)):
        driver.atmosphere = driver.step_device().atmosphere
        if patch is not None:
            history.append(dict(power_w=float(patch.power_w),
                                burnt=float(cp.sum(patch.state.data["fuel_frac"][1:-1, 1:-1] < 1.0))))
    return mesh, driver, receipt, history


def wrf_twin(*, u=5.0, nz=NZ, ztop=ZTOP, dt=TWIN_DT, sr=8, **fire):
    """``(state, cfg, physics)``: the WRF-route ARW domain with the patch's fire grid as its SFIRE
    grid (``sr`` fire cells per atmosphere cell), flat, dry physics off but 3-D Smagorinsky mixing and
    w damping (as WRF's ideal fire cases mix), uniform wind ``u``."""
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import initialize_physics
    from woof.core.state import adopt_wrf_theta_carrier

    ny_f, nx_f = FIRE_SHAPE
    if nx_f % sr or ny_f % sr:
        raise ValueError("the fire grid must refine the twin's cells exactly")
    values = dict(nx=nx_f // sr, ny=ny_f // sr, nz=nz, dx=FIRE_DX * sr, dy=FIRE_DX * sr, ztop=ztop,
                  dt=dt, run_seconds=0.0, time_step_sound=4, moist=True, mp_physics=0,
                  sf_sfclay_physics=0, sf_surface_physics=0, bl_pbl_physics=0, ra_physics=0,
                  cu_physics=0, km_opt=3, w_damping=1, ifire=2, sr_x=sr, sr_y=sr,
                  fire_topo_from_atm=1)
    values.update({**FIRE, **fire})
    cfg = RunConfig(**values)
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 300.0 + 0.0 * np.asarray(z, np.float64),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(cfg, coord, base, lambda z: 0.0 * np.asarray(z, np.float64))
    state.u[...] = cp.float32(u)
    state.v[...] = cp.float32(0.0)
    adopt_wrf_theta_carrier(state)
    shape = (cfg.ny, cfg.nx)
    physics = initialize_physics(
        state, cfg, landmask=np.ones(shape), tsk=np.full(shape, 300.0),
        soil_temperature=np.full((4, *shape), 299.0), soil_moisture=np.full((4, *shape), 0.3),
        liquid_moisture=np.full((4, *shape), 0.3), ivgtyp=np.full(shape, 10), isltyp=np.full(shape, 6),
        vegfra=55.0, tmn=290.0, swdown=0.0, glw=300.0, pblh=500.0)
    # The patch's roughness (FirePatchSettings.z0) under the twin's fire-wind log law.
    physics.fields["znt"][...] = cp.float32(0.1)
    physics.fire.data["fz0"][...] = cp.float32(0.1)
    return state, cfg, physics


__all__ = ["FIRE", "FIRE_DX", "FIRE_SHAPE", "build", "run_hex", "settings", "wrf_twin"]
