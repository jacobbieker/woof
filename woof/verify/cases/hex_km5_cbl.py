"""Hex SMS-3DTKE (km_opt=5) against the WRF route on a dry convective boundary layer.

docs/hex-km5.md, verification item 4. The hex route has no planar periodic mesh (its mesh checks
and LES weights are spherical only), so, as the hex obstacle and fire-patch cases do
(:mod:`woof.verify.cases.hex_obstacles`), the hex domain is a small non-rotating sphere: the
icosahedral Voronoi mesh at ``level``, its radius set so that the mean cell area is a
``dx`` x ``dx`` square. The WRF-route twin is a doubly periodic ``nx`` x ``nx`` grid at ``dx``.

Both start at rest from the same dry sounding (``THETA0 + LAPSE z``) on 40 levels of 100 m (the
WRF route's eta levels are placed at the hex heights in the base state), with the same small
random theta perturbation in the lowest levels, and both closures read the same prescribed,
horizontally uniform surface fields (ust, hfx, qfx, br, rmol, wspd): on the WRF route no surface
layer runs (``sf_sfclay_physics = 0``) and the fields are set once; on hex they are bound to the
frame once. Same timestep, no Coriolis, w-Rayleigh damping in the top 40 %.

What is compared: horizontally averaged profiles of theta, TKE and the vertical diffusivity, and
the closure's own PBL height, every ``sample_minutes``. The meshes differ, so only the mean
state can agree; nothing here is point-wise.

``main`` runs one route (``--route hex`` or ``--route wrf``) and writes an npz of profiles;
``compare`` reads two and prints the differences.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

THETA0 = 300.0
LAPSE = 0.003
NZ = 40
ZTOP = 4000.0
G = 9.80616
CP = 1004.5
RD = 287.0
#: Prescribed surface fields: a 100 W m-2 heat flux under a light-wind convective surface layer.
SURFACE = dict(ust=0.25, hfx=100.0, qfx=0.0, br=-0.5, rmol=-0.05, wspd=1.0)
#: Theta perturbation: uniform +-AMPLITUDE K in the lowest PERTURBED levels.
AMPLITUDE = 0.25
PERTURBED = 4


def sounding(z):
    return THETA0 + LAPSE * np.asarray(z, np.float64)


def exner_of(z):
    """Hydrostatic dry exner of the sounding with p = 1000 hPa at z = 0."""
    theta = sounding(z)
    return 1.0 - G / (CP * LAPSE) * np.log(theta / THETA0)


def _perturbation(shape, seed):
    rng = np.random.default_rng(seed)
    return AMPLITUDE * (2.0 * rng.random(shape) - 1.0)


def _mean_profiles(theta, tke, kh, weights=None):
    def mean(a):
        a = np.asarray(a, np.float64)
        return a.mean(axis=1) if weights is None else (a * weights[None]).sum(axis=1) / weights.sum()
    return mean(theta), mean(tke), mean(kh)


def run_hex(*, level, dx, dt, sub_steps, hours, sample_minutes, seed):
    import cupy as cp

    import woof.hex.driver as hex_driver
    from woof.hex.config_v841 import V841DryDycoreConfig
    from woof.hex.cuda_driver import CudaDryDycoreDriver
    from woof.hex.cuda_physics_prep_v841 import CudaMpasToPhysGeometryV841, prepare_mpas_to_phys_cuda_v841
    from woof.hex.cuda_physics_v841 import CudaMpasStageSourcesV842
    from woof.hex.mpasphys.compile_v842 import MpasPhysicsKernelCache
    from woof.hex.driver import TerrainMetrics
    from woof.hex.dynamics_v841 import V841ReferenceWindProfiles
    from woof.hex.sms3dtke_frame import Sms3dtkeLesV842
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.vertical import build_vertical_grid, runtime_vertical_vectors
    from woof.verify.cases.hex_obstacles import _f32, sphere_mesh

    n_cells = 10 * 4 ** level + 2
    radius = math.sqrt(n_cells * dx * dx / (4.0 * math.pi))
    mesh = sphere_mesh(level, radius=radius)
    nc, mx = mesh.dimensions["nCells"], mesh.dimensions["maxEdges"]

    def uniform(m, terrain, **kw):
        kw.update(scheme="specified", specified_zw=np.linspace(0.0, ZTOP, NZ + 1),
                  xnutr=0.2, damping_start=0.6 * ZTOP)
        return build_vertical_grid(m, terrain, **kw)

    original = hex_driver.build_vertical_grid
    hex_driver.build_vertical_grid = uniform
    try:
        case = hex_driver.make_synthetic_x1_case(mesh, n_vert_levels=NZ, ztop=ZTOP,
                                                 perturbation_amplitude=0.0, wind_speed=0.0, n_scalars=2)
    finally:
        hex_driver.build_vertical_grid = original
    zgrid = np.asarray(case.vertical_grid.zgrid, np.float64)
    zmid = 0.5 * (zgrid[:-1] + zgrid[1:])
    zz = np.asarray(case.vertical_grid.zz, np.float64)
    exner = exner_of(zmid)
    theta_base = sounding(zmid)
    pressure = 1.0e5 * exner ** (CP / RD)
    density = pressure / (RD * theta_base * exner)
    rho = density / zz
    theta = theta_base.copy()
    theta[:PERTURBED] += _perturbation((PERTURBED, theta.shape[1]), seed)
    reference = replace(case.reference, rho_base=rho.copy(), rho_theta_base=rho * theta_base,
                        pressure_base=pressure, exner_base=exner)
    state = replace(case.state, rho=rho, rho_theta=rho * theta, rho_u=np.zeros_like(case.state.rho_u),
                    scalars=np.zeros_like(case.state.scalars))
    vertical = replace(case.vertical_grid, **runtime_vertical_vectors(case.vertical_grid))
    config = V841DryDycoreConfig(
        config_dt=dt, config_number_of_sub_steps=sub_steps, config_dynamics_split_steps=3,
        config_split_dynamics_transport=True, config_monotonic=False, config_positive_definite=False,
        config_apvm_upwinding=0.5, config_xnutr=0.2, config_zd=0.6 * ZTOP,
        config_horiz_mixing="2d_smagorinsky",
        config_len_disp=float(np.sqrt(np.asarray(mesh.arrays["areaCell"]).min())),
        config_les_model="sms_3dtke", config_les_surface="none", config_mix_scalars=True)
    terrain = TerrainMetrics(np.zeros((NZ + 1, nc, mx), np.float32), np.zeros((NZ + 1, nc, mx), np.float32))
    wind = V841ReferenceWindProfiles(np.zeros(NZ, np.float32), np.zeros(NZ, np.float32))
    names = ("qv", "tke")
    les = Sms3dtkeLesV842(mesh, vertical, wind, config, names, theta_base.astype(np.float32),
                          physics_mode="correct")
    driver = CudaDryDycoreDriver.from_host(mesh, _f32(state), _f32(vertical), _f32(reference), config,
                                           terrain_metrics=terrain, reference_wind_profiles=wind,
                                           les_dissipation=les)
    les.set_closure_surface({name: np.full(nc, value, np.float32) for name, value in SURFACE.items()})
    held = {}
    # The analytic sphere carries no MPAS init reconstruction table: build it as mpas_init_reconstruct does.
    coeffs = HexVarGeometry.from_mesh(mesh).coeffs_reconstruct
    geometry = CudaMpasToPhysGeometryV841.from_host({**mesh.arrays, "coeffs_reconstruct": coeffs})
    physics_cache = MpasPhysicsKernelCache(capability=driver.cache.capability,
                                           cache_dir=Path(driver.cache.cache_directory) / "mpasphys")

    def reconstruct_cell_winds():
        # The suite runtime reconstructs the cell winds at each outer step and the frame holds them.
        les.winds = prepare_mpas_to_phys_cuda_v841(driver.atmosphere, scalar_names=names, geometry=geometry,
                                                   kernel_cache=physics_cache, registry_scalar_names=names)

    def stage(*, rk_step, dynamics_substep, state, saved, diagnostics):
        if "sources" not in held:
            held["sources"] = CudaMpasStageSourcesV842(
                cp.zeros_like(state.rho), cp.zeros_like(state.rho_u), cp.zeros_like(state.rho_theta),
                cp.zeros_like(state.scalars), diabatic_theta=cp.zeros_like(state.rho_theta))
        return held["sources"]

    area = np.asarray(mesh.arrays["areaCell"], np.float64)
    steps = int(round(hours * 3600.0 / dt))
    every = int(round(sample_minutes * 60.0 / dt))
    samples = []

    def sample(step):
        atm = driver.atmosphere
        rho_now = cp.asnumpy(atm.state.rho[:, :nc]).astype(np.float64)
        th = cp.asnumpy(atm.state.rho_theta[:, :nc]).astype(np.float64) / rho_now
        tke = cp.asnumpy(atm.state.scalars[1, :, :nc]).astype(np.float64)
        kh = cp.asnumpy(les.closure.ws["khv"]).astype(np.float64).reshape(-1, nc)[:NZ]
        hpbl = cp.asnumpy(les.closure.ws["hpbl"]).astype(np.float64)
        w = cp.asnumpy(atm.saved.vertical_velocity[:, :nc])
        mth, mtke, mkh = _mean_profiles(th, tke, kh, area)
        samples.append(dict(step=step, seconds=step * dt, theta=mth, tke=mtke, kh=mkh,
                            pblh=float((hpbl * area).sum() / area.sum()),
                            w_max=float(np.abs(np.asarray(w, np.float64)).max()),
                            finite=bool(np.isfinite(th).all() and np.isfinite(tke).all())))

    sample(0)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        held.clear()
        reconstruct_cell_winds()
        result = driver._step_device_v841(physics_stage_callback=stage, physics_mass_loading_count=1)
        driver.atmosphere = result.atmosphere
        if step % every == 0:
            sample(step)
    return dict(route="hex", z=zmid[:, 0], samples=samples, seconds=time.perf_counter() - started,
                cells=nc, radius=radius, dx=dx, dt=dt,
                dc_edge=(float(np.min(mesh.arrays["dcEdge"])), float(np.max(mesh.arrays["dcEdge"]))))


def run_wrf(*, nx, dx, dt, sound, hours, sample_minutes, seed):
    import cupy as cp

    from woof.config import RunConfig, validate_run_config
    from woof.core.dycore import run_steps
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest

    zw = np.linspace(0.0, ZTOP, NZ + 1)
    p_w = 1.0e5 * exner_of(zw) ** (CP / RD)
    eta = (p_w - p_w[-1]) / (p_w[0] - p_w[-1])
    cfg = validate_run_config(RunConfig(
        nx=nx, ny=nx, nz=NZ, dx=dx, dy=dx, ztop=ZTOP, dt=dt, run_seconds=0.0, time_step_sound=sound,
        moist=False, mp_physics=0, bl_pbl_physics=0, sf_sfclay_physics=0, sf_surface_physics=0,
        km_opt=5, diff_opt=2, isfflx=1, ra_physics=0, cu_physics=0, bldt=0.0, radt=0.0,
        damp_opt=3, zdamp=0.4 * ZTOP, dampcoef=0.2, case="hex_km5_cbl"))
    coord = make_vertical_coord(NZ, eta_levels=eta)
    base = make_base_state(coord, sounding, p_surf=1.0e5, ztop=ZTOP)
    state = init_at_rest(cfg, coord, base)
    # No physics scheme runs: the dycore's km_opt = 5 reads the surface layer's fields from the physics
    # carrier, so a bare carrier holds the prescribed surface values, as a surface layer would write them.
    fields = {name: cp.full((nx, nx), value, dtype=cp.float32) for name, value in SURFACE.items()}
    fields["pblh"] = cp.zeros((nx, nx), cp.float32)
    fields["kpbl"] = cp.zeros((nx, nx), cp.int32)
    state.physics = SimpleNamespace(fields=fields, cam_ozone=None)
    pert = np.zeros(tuple(state.thp.shape))
    pert[:PERTURBED] = _perturbation((PERTURBED, nx, nx), seed)
    state.thp[...] += cp.asarray(pert, dtype=state.thp.dtype)
    phb = np.asarray(cp.asnumpy(state.phb), np.float64)
    # WRF's base-state geopotential is built with its own g (9.81), so its heights divide by that g.
    z_face = (phb if phb.ndim == 1 else phb.reshape(NZ + 1, -1)[:, 0]) / 9.81
    zmid = 0.5 * (z_face[:-1] + z_face[1:])
    thb = np.asarray(cp.asnumpy(state.thb), np.float64).reshape(-1)[:NZ]
    steps = int(round(hours * 3600.0 / dt))
    every = int(round(sample_minutes * 60.0 / dt))
    samples = []

    def sample(step):
        th = np.asarray(cp.asnumpy(state.thp), np.float64).reshape(NZ, -1) + thb[:, None]
        tke = np.asarray(cp.asnumpy(state.tke), np.float64).reshape(-1, nx * nx)[:NZ]
        kh = state.scratch((NZ, nx, nx), "smag_khv")
        kh = np.asarray(cp.asnumpy(kh), np.float64).reshape(NZ, -1)
        hpbl = fields["pblh"]
        mth, mtke, mkh = _mean_profiles(th, tke, kh)
        samples.append(dict(step=step, seconds=step * dt, theta=mth, tke=mtke, kh=mkh,
                            pblh=float(np.asarray(cp.asnumpy(hpbl)).mean()),
                            w_max=float(np.abs(cp.asnumpy(state.w)).max()),
                            finite=bool(np.isfinite(th).all() and np.isfinite(tke).all())))

    sample(0)
    started = time.perf_counter()
    for step in range(every, steps + 1, every):
        run_steps(state, cfg, every)
        sample(step)
    return dict(route="wrf", z=zmid, samples=samples, seconds=time.perf_counter() - started,
                cells=nx * nx, dx=dx, dt=dt, surface_after={k: float(np.asarray(cp.asnumpy(fields[k])).mean())
                                                            for k in SURFACE})


def save(result, path):
    keys = ("theta", "tke", "kh")
    np.savez(path, z=result["z"], seconds=np.array([s["seconds"] for s in result["samples"]]),
             pblh=np.array([s["pblh"] for s in result["samples"]]),
             w_max=np.array([s["w_max"] for s in result["samples"]]),
             **{k: np.stack([s[k] for s in result["samples"]]) for k in keys})
    meta = {k: v for k, v in result.items() if k not in ("z", "samples")}
    meta["finite"] = all(s["finite"] for s in result["samples"])
    Path(str(path) + ".json").write_text(json.dumps(meta, indent=1))


def mixed_layer_top(z, theta):
    """Height of the largest d(theta)/dz above the lowest level: the inversion."""
    grad = np.diff(theta) / np.diff(z)
    k = int(np.argmax(grad[1:])) + 1
    return float(0.5 * (z[k] + z[k + 1]))


def column_warming(z, warming):
    """Integral of the theta change over height (K m), from the ground: the lowest level's change holds below it."""
    return float(np.trapezoid(warming, z) + warming[0] * z[0])


def compare(hex_path, wrf_path):
    a, b = np.load(hex_path), np.load(wrf_path)
    z = a["z"]
    out = []
    for i, t in enumerate(a["seconds"]):
        j = int(np.argmin(np.abs(b["seconds"] - t)))
        thb = np.interp(z, b["z"], b["theta"][j])
        tkeb = np.interp(z, b["z"], b["tke"][j])
        khb = np.interp(z, b["z"], b["kh"][j])
        below = z < 2000.0
        out.append(dict(
            minutes=float(t / 60.0),
            theta_max_abs_diff=float(np.abs(a["theta"][i] - thb)[below].max()),
            theta_sfc=(float(a["theta"][i][0]), float(thb[0])),
            zi=(mixed_layer_top(z, a["theta"][i]), mixed_layer_top(z, thb)),
            pblh=(float(a["pblh"][i]), float(b["pblh"][j])),
            tke_max=(float(a["tke"][i][below].max()), float(tkeb[below].max())),
            tke_column=(float(np.trapezoid(a["tke"][i][below], z[below])),
                        float(np.trapezoid(tkeb[below], z[below]))),
            kh_max=(float(a["kh"][i][below].max()), float(khb[below].max())),
            heat_gain=(column_warming(z, a["theta"][i] - a["theta"][0]),
                       column_warming(z, thb - np.interp(z, b["z"], b["theta"][0]))),
            w_max=(float(a["w_max"][i]), float(b["w_max"][j]))))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--route", choices=("hex", "wrf", "compare"), required=True)
    parser.add_argument("--dx", type=float, default=4000.0)
    parser.add_argument("--dt", type=float, default=10.0)
    parser.add_argument("--level", type=int, default=5)
    parser.add_argument("--sub-steps", type=int, default=4)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--sample-minutes", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hex", type=Path)
    parser.add_argument("--wrf", type=Path)
    args = parser.parse_args(argv)
    if args.route == "compare":
        rows = compare(args.hex, args.wrf)
        args.out.write_text(json.dumps(rows, indent=1))
        for row in rows:
            print(json.dumps(row))
        return 0
    if args.route == "hex":
        result = run_hex(level=args.level, dx=args.dx, dt=args.dt, sub_steps=args.sub_steps,
                         hours=args.hours, sample_minutes=args.sample_minutes, seed=args.seed)
    else:
        result = run_wrf(nx=args.nx, dx=args.dx, dt=args.dt, sound=args.sub_steps, hours=args.hours,
                         sample_minutes=args.sample_minutes, seed=args.seed)
    save(result, args.out)
    last = result["samples"][-1]
    print(json.dumps(dict(route=result["route"], seconds=result["seconds"], pblh=last["pblh"],
                          w_max=last["w_max"], finite=all(s["finite"] for s in result["samples"]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
