"""Street-canyon benchmark for the opt-in resolved obstacles (obstacle_opt=1).

A periodic row of 2-D street canyons, street width W = 20 m and building
width 20 m, resolved with 10 cells per W (dx = dz = 2 m).  The aspect ratio
H/W is the case's parameter (``aspect``, default 1: H = 20 m).  The flow
is neutral and dry, under the 3-D Smagorinsky LES closure (km_opt = 3). A
uniform body force, adjusted every step, holds the mean wind at 5 m/s above
2H (a constant-flow-rate drive, as in channel LES). The domain is quasi-2-D: four rows in y, periodic.

At H/W = 1 the canyon is in the skimming-flow regime. One primary vortex
fills it, with its centre near mid-width and slightly above mid-height, and
with reverse flow along the floor. Wind-tunnel and LES references for that
are Brown et al. (2000), Liu and Barth (2002), and Li, Liu and Leung (2008).
At H/W = 2 the primary vortex sits in the upper canyon and drives a weaker,
counter-rotating one below it, so the floor flow turns forward again (Li,
Liu and Leung 2008, LES at H/W = 2, 3 and 5; Sini, Anquetin and Mestayer
1996).
``run`` returns:

* ``vortex_x``, ``vortex_z``: the vortex centre from the in-canyon
  streamfunction, as fractions of W and H;
* ``floor_u``: the mean along-street wind one cell above the floor at the
  canyon centre, over the 2H reference wind (negative is reverse flow);
* ``roof_u``: the same at roof height;
* ``leak``: the rms wind inside the buildings, over the reference wind;
* ``vortices``: the number of stacked recirculation cells, from the sign
  changes of the mean along-street wind up the canyon's centre column
  (below the roof);
* ``nan``: whether anything went non-finite;
* ``vortex_psi``: the in-canyon streamfunction minimum, over u_ref H (the
  primary vortex's strength);
* ``circulation``, ``upflow``: :func:`street_circulation`, the vortex's
  strength where the street is not strictly 2-D, and how far it is from that.

``heat`` (``"leeward"``, ``"windward"``, ``"walls"`` or ``"all"``) turns on
the obstacle heat exchange (obstacle_heat_opt = 1) with the named surfaces
``delta_t`` K warmer than the air beside them at the start: the leeward wall
is the canyon's upstream wall (x = 0), the windward wall its downstream one
(x = W), ``"all"`` adds the roofs.  The run then also returns the mean
surface heat flux (``wall_flux_w_m2``, W m-2 of real heat, hc (T_s - T)),
the canyon's mean potential-temperature rise ``canyon_theta_rise`` (K) and
the heat budget: ``budget_air_j`` (cp times the change of the domain's
mass-weighted potential temperature, J per metre of street) against
``budget_surface_j`` (the surfaces' heat in the same theta units, summed
over the steps), with ``budget_closure`` their ratio.  With heat, a leeward
wall's buoyancy rises with the vortex's upward branch and strengthens it; a
windward wall's opposes the downward branch and weakens it (Kim and Baik
1999, 2001; Sini, Anquetin and Mestayer 1996).

The gates are deliberately wide bands around those published values.

``run_tracer`` is the chem check of ``obstacle_opt = 2``
(:mod:`woof.core.obstacle_scalars`): the canyon with the ``tracer_test``
chem set, ``passive_1`` starting at 1 everywhere (inside the buildings
too) and ``passive_2`` released from a ground-level line source along the
street's centre.  It returns the tracer left in the solid cells, each
row's mass change against what was put in, the smallest value anywhere and
the ledger's closure; under ``obstacle_opt = 1`` (``scalars=False``) the
same run shows what the buildings hold without the return.
"""
from __future__ import annotations

import numpy as np

from woof.config import RunConfig
from woof.core.grid import make_base_state, make_vertical_coord

H = 20.0
W = 20.0
B = 20.0
DX = 2.0
U_REF = 5.0
#: Constant-flow-rate drive: relaxation time (s) of the mean wind above 2H.
DRIVE_TAU_S = 10.0

GATES = {
    "vortex_x": (0.25, 0.75),
    "vortex_z": (0.35, 0.85),
    "floor_u": (None, 0.0),
    "roof_u": (0.0, None),
    "leak": (None, 0.05),
}
#: H/W = 2: two stacked vortices, the floor wind forward again.
GATES_ASPECT_2 = {
    "vortices": (1.5, 2.5),
    "floor_u": (0.0, None),
    "roof_u": (0.0, None),
    "leak": (None, 0.05),
}


def floor_drag(dz: float, z0: float = 0.01) -> float:
    """The ground's drag coefficient, the same log law the obstacles' walls
    use (woof.core.obstacles), for the first level dz/2 above it.  With no
    surface layer (sf_sfclay_physics = 0, isfflx = 0) the LES closure takes
    the ground's momentum flux from tke_drag_coefficient."""
    return (0.4 / np.log(0.5 * dz / z0)) ** 2


#: The canyon's heatable surfaces (woof.core.obstacles.HEAT_FACES slots).
HEAT_SURFACES = {"leeward": (0,), "windward": (1,), "walls": (0, 1),
                 "all": (0, 1, 4)}


def default_config(*, minutes: float = 10.0, aspect: float = 1.0,
                   heat: str | None = None, rows: int = 4) -> RunConfig:
    nx = int(round((W + B) / DX))
    height = aspect * W
    heated = {} if heat is None else dict(
        obstacle_heat_opt=1, obstacle_wall_temperature=300.0,
        obstacle_roof_temperature=300.0)
    return RunConfig(
        nx=nx, ny=rows, nz=int(round(5 * height / DX)), dx=DX, dy=DX,
        ztop=5 * height, dt=0.1,
        run_seconds=minutes * 60.0, km_opt=3, mix_isotropic=1, c_s=0.18,
        bl_pbl_physics=0, sf_sfclay_physics=0, moist=False, mp_physics=0,
        isfflx=0, tke_heat_flux=0.0,
        tke_drag_coefficient=float(floor_drag(DX)),
        time_step_sound=40, obstacle_opt=1, case="obstacle_canyon",
        **heated)


def _height(cfg: RunConfig) -> float:
    return cfg.ztop / 5.0


def morphology(cfg: RunConfig):
    """Buildings fill x in [W, W + B) of each period, at ztop / 5."""
    from woof.static.buildings import CartesianGrid, aggregate, block_raster
    raster = block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy,
                          [(W, W + B, 0.0, cfg.ny * cfg.dy, _height(cfg))])
    return aggregate([raster], CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy))


def build(cfg: RunConfig, morph=None):
    from woof.core import obstacles
    from woof.core.state import init_at_rest

    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: np.full_like(
        np.asarray(z, float), 300.0), p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_at_rest(cfg, coord, base)
    state.u[...] = U_REF
    if cfg.obstacle_opt:
        obstacles.attach(state, cfg, morphology(cfg) if morph is None
                         else morph)
    return state


def _drive(state, upper, cfg) -> None:
    """Uniform body-force increment holding the mean wind above 2H."""
    import cupy as cp
    mean = cp.mean(state.u[upper])
    gain = 1.0 - np.exp(-cfg.dt / DRIVE_TAU_S)
    state.u += (U_REF - mean) * cp.float32(gain)


def street_circulation(u, w, z_w, height, width, ref):
    """``(circulation, upflow)`` of a street section: ``u`` ``(nlev, n)`` on
    the layers and ``w`` ``(nlev + 1, n)`` on the levels, ``n`` equal columns
    from the leeward wall (x = 0) to the windward one.

    ``circulation`` is the line integral of the wind around the loop through
    the first and last columns and the lowest and highest layers below the
    roofs, over ``ref height``: positive for the skimming-flow vortex, up the
    leeward wall and down the windward one.  Unlike the streamfunction of
    ``u`` alone it does not take a street the air also enters along its axis
    for a vortex; ``upflow`` is that part, the mean vertical wind at the
    highest level below the roofs over ``ref`` (0 for a 2-D street)."""
    z_mass = 0.5 * (z_w[1:] + z_w[:-1])
    top = int(np.count_nonzero(z_mass < height)) - 1
    across = width * (u.shape[1] - 1) / u.shape[1]
    up = 0.5 * (w[:-1] + w[1:])[:top + 1]
    loop = (u[top].mean() - u[0].mean()) * across \
        + (up[:, 0].mean() - up[:, -1].mean()) * (z_mass[top] - z_mass[0])
    return float(loop / (ref * height)), float(w[top].mean() / ref)


def _metrics(u, w, z_mass, z_w, cfg, nan, *, u_sq=None) -> dict:
    nx = cfg.nx
    H = _height(cfg)
    x = (np.arange(nx) + 0.5) * cfg.dx
    street = x < W
    zc = z_mass
    in_canyon = zc < H
    ref = float(u[(zc > 1.9 * H) & (zc < 2.1 * H)][:, :nx].mean())
    # Streamfunction psi(x, z) = int_0^z u dz on the mass columns.
    um = 0.5 * (u[:, :nx] + u[:, 1:nx + 1])
    dz = np.diff(z_w)
    psi = np.cumsum(um * dz[:, None], axis=0)
    sub = np.where(in_canyon[:, None] & street[None], psi, np.inf)
    kz, ix = np.unravel_index(np.argmin(sub), sub.shape)
    centre_col = int(np.argmin(np.abs(x - 0.5 * W)))
    floor_u = float(um[0, centre_col]) / ref
    roof = int(np.argmin(np.abs(zc - H)))
    roof_u = float(um[roof, centre_col]) / ref
    solid = (~street)[None] & in_canyon[:, None]
    # rms over time and y inside the buildings (u_sq), not the rms of the
    # mean, so opposite interior motions cannot cancel.
    leak = float(np.sqrt(np.mean((um * um if u_sq is None
                                  else u_sq)[solid]))) / ref
    column = um[in_canyon, centre_col]
    circulation, upflow = street_circulation(um[:, street], w[:, street],
                                             z_w, H, W, ref)
    vortices = int(np.count_nonzero(np.diff(np.sign(column)) != 0))
    return dict(vortex_x=float(x[ix] / W), vortex_z=float(zc[kz] / H),
                vortex_psi=float(-sub[kz, ix] / (ref * H)),
                circulation=circulation, upflow=upflow,
                floor_u=floor_u, roof_u=roof_u, leak=leak, u_ref=ref,
                vortices=vortices, centre_u=(column / ref).tolist(),
                nan=bool(nan))


def sample_steps(n_total: int, n_avg: int, every: int = 10) -> range:
    """The steps averaged: every ``every``-th step of the last ``n_avg``,
    counted from the window's own start, so a valid window always holds
    its first step."""
    if not 1 <= n_avg <= n_total:
        raise ValueError(f"the averaging window ({n_avg} steps) must hold "
                         f"at least one step of the run ({n_total} steps)")
    return range(n_total - n_avg, n_total, every)


def heat_surfaces(state, heat: str, delta_t: float) -> np.ndarray:
    """Hold the ``heat`` surfaces ``delta_t`` K above the air beside them
    (its initial temperature) and switch every other surface off; returns
    the heated cells' Exner function (host, float64)."""
    import cupy as cp

    from woof.core import constants as c
    cells = state._obstacle_heat
    flat = cells.cell.astype(np.int64)
    theta = cp.asnumpy(state.prognostic_theta()).astype(np.float64).ravel()
    # The state starts at rest, so its pressure is the base state's (the
    # diagnosed state.p is still unset before the first step).
    pb = cp.asnumpy(state.pb).astype(np.float64)
    if pb.ndim == 1:
        pb = np.broadcast_to(pb[:, None, None], state.thp.shape)
    exner = (pb.ravel()[flat] / c.P0) ** c.RCP
    ts = np.zeros_like(cells.ts)
    for slot in HEAT_SURFACES[heat]:
        on = cells.ts[:, slot] > 0
        ts[on, slot] = theta[flat[on]] * exner[on] + delta_t
    cells.ts = ts
    cells.upload()
    cells.flux_out = cp.zeros((cells.count, 5), cp.float32)
    return exner


def _theta_content(state, cfg) -> float:
    """The domain's mass-weighted potential temperature (K kg per metre of
    street per y row), float64 on the host."""
    import cupy as cp

    from woof.core import constants as c
    mut = cp.asnumpy(state.total_mu()).astype(np.float64)
    c1h = cp.asnumpy(state.c1h).astype(np.float64)
    c2h = cp.asnumpy(state.c2h).astype(np.float64)
    dnw = np.abs(cp.asnumpy(state.dnw).astype(np.float64))
    theta = cp.asnumpy(state.prognostic_theta()).astype(np.float64)
    mass = (c1h[:, None, None] * mut[None] + c2h[:, None, None]) \
        * dnw[:, None, None] * cfg.dx * cfg.dy / c.G
    return float((mass * theta).sum()) / (cfg.ny * cfg.dy)


def _surface_theta_watts(cells, cfg) -> float:
    """The surfaces' heat into the air this step (theta units, W per metre
    of street per y row): -sum(sf A) from the kernel's last stage."""
    import cupy as cp
    sf = cp.asnumpy(cells.flux_out).astype(np.float64)
    dz = cells.dz.astype(np.float64)
    area = (sf[:, 0:2].sum(axis=1) * dz * cfg.dy
            + sf[:, 2:4].sum(axis=1) * dz * cfg.dx + sf[:, 4] * cfg.dx * cfg.dy)
    return float(-area.sum()) / (cfg.ny * cfg.dy)


def run(outdir=None, *, minutes: float = 10.0, average_minutes: float = 4.0,
        aspect: float = 1.0, heat: str | None = None,
        delta_t: float = 10.0, rows: int = 4, noise: float = 0.0,
        seed: int = 0) -> dict:
    """One canyon run.  Four rows from a start uniform in y stay identical
    for the whole run: the case is strictly 2-D.  ``rows`` (each DX along
    the street) with ``noise`` (m/s, uniform random in the starting u, from
    ``seed``) makes it 3-D, which changes the answer once a wall is heated.
    ``circulation_minutes`` is each minute's circulation and
    ``circulation_rows`` each row's over the averaging window."""
    import cupy as cp

    from woof.core import constants as c
    from woof.core.dycore import run_steps, stability_report
    from woof.core.obstacles import layer_heights

    cfg = default_config(minutes=minutes, aspect=aspect, heat=heat, rows=rows)
    state = build(cfg)
    if noise:
        kick = np.random.default_rng(seed).uniform(-noise, noise, state.u.shape)
        kick[..., cfg.nx] = kick[..., 0]          # the same face, a period on
        state.u += cp.asarray(kick.astype(np.float32))
    if heat is not None:
        exner = heat_surfaces(state, heat, delta_t)
        cells = state._obstacle_heat
        content0 = _theta_content(state, cfg)
        surface = 0.0
        flux_sum = 0.0
        theta0 = cp.asnumpy(state.prognostic_theta()).astype(np.float64)
    z_w = layer_heights(state)[:, 0, 0]
    z_mass = 0.5 * (z_w[1:] + z_w[:-1])
    upper = cp.asarray(np.flatnonzero(z_mass > 2 * _height(cfg)))
    n_total = int(round(cfg.run_seconds / cfg.dt))
    n_avg = int(round(average_minutes * 60.0 / cfg.dt))
    sampled = set(sample_steps(n_total, n_avg))
    u_sum = np.zeros((cfg.nz, cfg.nx + 1))
    u_sq = np.zeros((cfg.nz, cfg.nx))
    w_sum = np.zeros((cfg.nz + 1, cfg.nx))
    columns = int(np.count_nonzero((np.arange(cfg.nx) + 0.5) * cfg.dx < W))
    row_u = np.zeros((cfg.nz, cfg.ny, columns))
    row_w = np.zeros((cfg.nz + 1, cfg.ny, columns))
    minute_u, minute_w = np.zeros((cfg.nz, columns)), np.zeros((cfg.nz + 1, columns))
    per_minute = max(int(round(60.0 / cfg.dt)), 1)
    circulation_minutes = []
    at_2h = cp.asarray((z_mass > 1.9 * _height(cfg)) & (z_mass < 2.1 * _height(cfg)))
    minute_ref = 0.0
    for step in range(n_total):
        run_steps(state, cfg, n=1)
        _drive(state, upper, cfg)
        if heat is not None:
            surface += cfg.dt * _surface_theta_watts(cells, cfg)
            if step in sampled:
                sf = cp.asnumpy(cells.flux_out).astype(np.float64)
                on = cells.ts > 0
                # Real heat: -pi sf = hc (T_s - T), W m-2 per surface.
                flux_sum += float((-sf * exner[:, None])[on].mean())
        if step in sampled:
            u = cp.asnumpy(state.u).astype(np.float64)
            u_sum += u.mean(axis=1)
            um = 0.5 * (u[..., :cfg.nx] + u[..., 1:])
            u_sq += (um * um).mean(axis=1)
            w = cp.asnumpy(state.w).astype(np.float64)
            w_sum += w.mean(axis=1)
            row_u += um[..., :columns]
            row_w += w[..., :columns]
        if step % 10 == 0:
            face = cp.asnumpy(state.u[..., :columns + 1].mean(axis=1)).astype(np.float64)
            minute_ref += float(cp.mean(state.u[..., :cfg.nx], axis=(1, 2))[at_2h].mean())
            minute_u += 0.5 * (face[:, 1:] + face[:, :-1])
            minute_w += cp.asnumpy(state.w[..., :columns].mean(axis=1)).astype(np.float64)
        if (step + 1) % per_minute == 0:
            count = len(range(step + 1 - per_minute, step + 1, 10))
            circulation_minutes.append(street_circulation(
                minute_u / count, minute_w / count, z_w, _height(cfg), W,
                minute_ref / count)[0])
            minute_u[:] = 0.0
            minute_w[:] = 0.0
            minute_ref = 0.0
    samples = len(sampled)
    metrics = _metrics(u_sum / samples, w_sum / samples, z_mass, z_w, cfg,
                       stability_report(state)["nan"],
                       u_sq=u_sq / samples)
    metrics["circulation_minutes"] = circulation_minutes
    metrics["circulation_rows"] = [
        street_circulation(row_u[:, j] / samples, row_w[:, j] / samples, z_w,
                           _height(cfg), W, metrics["u_ref"])[0]
        for j in range(cfg.ny)]
    metrics["obstacles"] = getattr(state, "_obstacles_receipt", None)
    if heat is not None:
        air = c.CP * (_theta_content(state, cfg) - content0)
        theta = cp.asnumpy(state.prognostic_theta()).astype(np.float64)
        x = (np.arange(cfg.nx) + 0.5) * cfg.dx
        zc = z_mass
        in_canyon = (zc < _height(cfg))[:, None, None] & (x < W)[None, None]
        in_canyon = np.broadcast_to(in_canyon, theta.shape)
        metrics.update(
            heat=heat, delta_t=delta_t,
            wall_flux_w_m2=flux_sum / max(samples, 1),
            canyon_theta_rise=float((theta - theta0)[in_canyon].mean()),
            budget_air_j=air, budget_surface_j=surface,
            budget_closure=air / surface if surface else float("nan"))
    return metrics


def facet_start(state, heat: str, delta_t: float) -> np.ndarray:
    """Start every facet (obstacle_heat_opt = 2) at the temperature of the
    air beside it, the ``heat`` surfaces ``delta_t`` K above it; returns
    each heated cell's Exner function (host, float64)."""
    import cupy as cp

    from woof.core import constants as c
    cells, facets = state._obstacle_heat, state._obstacle_facets
    flat = cells.cell.astype(np.int64)
    theta = cp.asnumpy(state.prognostic_theta()).astype(np.float64).ravel()
    pb = cp.asnumpy(state.pb).astype(np.float64)
    if pb.ndim == 1:
        pb = np.broadcast_to(pb[:, None, None], state.thp.shape)
    exner = (pb.ravel()[flat] / c.P0) ** c.RCP
    n_cell, n_slot = np.nonzero(facets.slot_face >= 0)
    face = facets.slot_face[n_cell, n_slot]
    start = theta[flat[n_cell]] * exner[n_cell]
    start += np.where(np.isin(n_slot, HEAT_SURFACES[heat]), delta_t, 0.0)
    facets.t_hi[face] = start.astype(np.float32)[:, None]
    facets.t_lo[face] = 0.0
    facets.upload()
    return exner


def facet_areas(state, cfg) -> np.ndarray:
    """Each facet's area (m2): dz dy on an x facade, dz dx on a y facade,
    dx dy on a roof."""
    cells, facets = state._obstacle_heat, state._obstacle_facets
    n_cell, n_slot = np.nonzero(facets.slot_face >= 0)
    face = facets.slot_face[n_cell, n_slot]
    dz = cells.dz.astype(np.float64)[n_cell]
    area = np.where(n_slot < 2, dz * cfg.dy,
                    np.where(n_slot < 4, dz * cfg.dx, cfg.dx * cfg.dy))
    out = np.zeros(facets.count)
    out[face] = area
    return out


def facet_storage(state) -> np.ndarray:
    """Each facet's slab heat content (J m-2 over a 0 K origin), float64."""
    import cupy as cp
    facets = state._obstacle_facets
    temperature = (cp.asnumpy(facets.device["t_hi"]).astype(np.float64)
                   + cp.asnumpy(facets.device["t_lo"]))
    nodes = temperature.shape[1]
    weight = np.ones(nodes)
    weight[0] = weight[-1] = 0.5
    h = facets.thickness.astype(np.float64) / (nodes - 1)
    return (facets.heat_capacity.astype(np.float64) * h) * (temperature @ weight)


def run_facets(*, minutes: float = 1.0, heat: str = "leeward",
               delta_t: float = 10.0, rows: int = 4,
               material: str = "concrete", indoor: float = 300.0,
               sun: dict | None = None, longwave: dict | None = None) -> dict:
    """The heated canyon under the facet energy balance (obstacle_heat_opt
    = 2): every facet starts at the air beside it, the ``heat`` ones
    ``delta_t`` K warmer, and the slabs then evolve.  Returns the budgets:
    ``budget_closure`` the air's theta gain over the surfaces' heat in the
    same theta units (as :func:`run`); ``facet_closure`` the slabs' change
    of heat content over the heat their two surfaces took
    (sum dt (q_surf + q_inside) A); ``exchange_closure`` the air's real
    heat gain over the heat the facets' outside surfaces gave up; with
    ``wall_flux_w_m2`` the heated facets' mean flux into the air over the
    run and ``skin_drop_k`` their mean skin cooling.  ``sun`` prescribes the
    shortwave (``Facets.sun_override``) and ``longwave`` the longwave
    (``Facets.lw_override``); ``absorbed_sw_j`` is then the heat
    the facets absorbed, and ``lit_fraction`` the share of facets in the
    beam at the end."""
    import dataclasses

    import cupy as cp

    from woof.core import constants as c
    from woof.core.dycore import run_steps, stability_report
    from woof.core.obstacles import layer_heights

    cfg = dataclasses.replace(
        default_config(minutes=minutes, heat=heat, rows=rows),
        obstacle_heat_opt=2, obstacle_indoor_temperature=indoor,
        obstacle_wall_material=material, obstacle_roof_material=material)
    state = build(cfg)
    exner = facet_start(state, heat, delta_t)
    facets = state._obstacle_facets
    facets.sun_override = sun
    facets.lw_override = longwave
    absorbed = 0.0
    n_cell, n_slot = np.nonzero(facets.slot_face >= 0)
    face = facets.slot_face[n_cell, n_slot]
    cell_exner = np.zeros(facets.count)
    cell_exner[face] = exner[n_cell]
    heated = np.zeros(facets.count, bool)
    heated[face] = np.isin(n_slot, HEAT_SURFACES[heat])
    area = facet_areas(state, cfg)
    per_row = cfg.ny * cfg.dy
    content0 = _theta_content(state, cfg)
    storage0 = facet_storage(state)
    skin0 = cp.asnumpy(facets.device["t_hi"][:, 0]).astype(np.float64)
    z_w = layer_heights(state)[:, 0, 0]
    z_mass = 0.5 * (z_w[1:] + z_w[:-1])
    upper = cp.asarray(np.flatnonzero(z_mass > 2 * _height(cfg)))
    surface_theta = surface_real = taken = flux_sum = 0.0
    n_total = int(round(cfg.run_seconds / cfg.dt))
    for _ in range(n_total):
        run_steps(state, cfg, n=1)
        _drive(state, upper, cfg)
        d = facets.device
        hflux = cp.asnumpy(d["hflux"]).astype(np.float64)
        q = (cp.asnumpy(d["q_surf"]).astype(np.float64)
             + cp.asnumpy(d["q_inside"]))
        surface_theta += cfg.dt * float((-hflux / cell_exner * area).sum()) / per_row
        surface_real += cfg.dt * float((-hflux * area).sum()) / per_row
        taken += cfg.dt * float((q * area).sum()) / per_row
        absorbed += cfg.dt * float((cp.asnumpy(d["q_sw"]).astype(np.float64)
                                    * area).sum()) / per_row
        flux_sum += float(-hflux[heated].mean())
    air = c.CP * (_theta_content(state, cfg) - content0)
    stored = float(((facet_storage(state) - storage0) * area).sum()) / per_row
    skin = cp.asnumpy(facets.device["t_hi"][:, 0]).astype(np.float64)
    return dict(
        nan=stability_report(state)["nan"], heat=heat, delta_t=delta_t,
        material=material, facets=facets.count,
        budget_air_j=air, budget_surface_j=surface_theta,
        budget_closure=air / surface_theta if surface_theta else float("nan"),
        facet_stored_j=stored, facet_taken_j=taken,
        facet_closure=stored / taken if taken else float("nan"),
        exchange_closure=(air * float(cell_exner[heated].mean()) / surface_real
                          if surface_real else float("nan")),
        wall_flux_w_m2=flux_sum / max(n_total, 1),
        skin_drop_k=float((skin0 - skin)[heated].mean()),
        absorbed_sw_j=absorbed,
        lit_fraction=(float(cp.asnumpy(facets.lit).mean())
                      if getattr(facets, "lit", None) is not None else 0.0),
        receipt=state._obstacles_receipt.get("facets"))


#: Line-source strength of run_tracer's passive_2 (ug kg-1 s-1 in the
#: source cells).
LINE_SOURCE_RATE = 1.0


def run_tracer(*, minutes: float = 1.0, scalars: bool = True,
               aspect: float = 1.0) -> dict:
    """The canyon with passive tracers (see the module docstring)."""
    import dataclasses

    import cupy as cp

    from woof.chem_table import state_attr
    from woof.core.chem_driver import _masses, chem_ledger_receipt
    from woof.core.dycore import run_steps, stability_report
    from woof.core.obstacles import _solid_cells, layer_heights

    cfg = dataclasses.replace(
        default_config(minutes=minutes, aspect=aspect),
        obstacle_opt=2 if scalars else 1, chem_sets="tracer_test")
    state = build(cfg)
    rows = state.chem.transported
    by_name = {row.name: row for row in rows}
    p1 = getattr(state, state_attr("passive_1"))
    p2 = getattr(state, state_attr("passive_2"))
    p1[...] = 1.0
    p2[...] = 0.0
    for row in rows:
        getattr(state, row.time_attr)[...] = getattr(state, row.state_attr)
    morph = morphology(cfg)
    _, solid, _ = _solid_cells(morph, layer_heights(state), cfg, 0)
    solid = solid > 0
    source = int(round(0.5 * W / cfg.dx))

    def mass(name):
        row = by_name[name]
        return float(_masses(state, cfg, [row],
                             (getattr(state, row.state_attr),),
                             state.mup)[0])

    start = {name: mass(name) for name in by_name}
    put = 0.0
    lowest = np.inf
    upper = cp.asarray(np.flatnonzero(
        0.5 * (layer_heights(state)[1:, 0, 0] + layer_heights(state)[:-1, 0, 0])
        > 2 * _height(cfg)))
    for _ in range(int(round(cfg.run_seconds / cfg.dt))):
        before = mass("passive_2")
        p2[0, :, source] += cp.float32(LINE_SOURCE_RATE * cfg.dt)
        put += mass("passive_2") - before
        run_steps(state, cfg, n=1)
        _drive(state, upper, cfg)
        lowest = min(lowest, float(cp.min(p1)), float(cp.min(p2)))
    host = {name: cp.asnumpy(getattr(state, by_name[name].state_attr))
            for name in by_name}
    receipt = chem_ledger_receipt(state)
    return dict(
        scalars=scalars,
        solid_max={name: float(np.abs(v[solid]).max()) for name, v in host.items()},
        open_mean={name: float(v[~solid].mean()) for name, v in host.items()},
        passive_1_change=(mass("passive_1") - start["passive_1"]) / start["passive_1"],
        passive_2_change=(mass("passive_2") - start["passive_2"] - put) / put,
        passive_2_put=put, lowest=lowest,
        ledger_closure=receipt["max_relative_closure"],
        walls=(getattr(state, "_obstacles_receipt", None) or {}).get("scalars"),
        nan=bool(stability_report(state)["nan"]))

