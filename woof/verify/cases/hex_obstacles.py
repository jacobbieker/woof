"""Hex benchmarks for the opt-in obstacles (``woof.hex.obstacles``).

The phase-1 cube and street canyon (:mod:`woof.verify.cases.obstacle_cube`,
:mod:`woof.verify.cases.obstacle_canyon`) on the hex dycore.  The hex route
has no planar periodic mesh (its mesh checks and LES weights are spherical
only), so the closed domain is a small sphere: an icosahedral Voronoi mesh of
radius ``R = 12 H / (2 pi)``, so the equator is the phase-1 box length 12H
and pole to pole is 6H.  By default (``balanced=True``) the frame rotates at
``-U_REF / (2 R)``, so Coriolis terms are nonzero and balance the solid-body
wind; ``balanced=False`` is the zero-Coriolis case.  The flow is a solid-body zonal
wind, held at ``U_REF`` above 2H on the equator by a body-force drive (the
phase-1 constant-flow-rate drive).  The dycore is the v8.4.1 dry resident
driver with 2-D Smagorinsky mixing; the ground takes the obstacles' own wall
law (``ground_wall=True``), as phase 1 took ``tke_drag_coefficient``.

``zoom > 1`` is the variable-resolution variant: a conformal (Moebius) zoom
puts spacing ``1/zoom`` of the uniform one at the obstacle and ``zoom`` times
it on the far side.

The mesh comes from the hex test suite's own generator
(``components/hex/tests/test_mesh_validation.graded_sphere_mesh``), so these
cases run from a source checkout.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

H = 20.0
#: MPAS cp (7 Rd / 2), the heat kernel's CP_F32.
CP_DRY = 1004.5
U_REF = 5.0
#: Constant-flow-rate drive relaxation time (s), as phase 1.
DRIVE_TAU_S = 10.0
#: Equal latitude bands run_canyon reports apart.
LATITUDE_ROWS = 5
#: Relaxation time (s) of the wind along the street.
AXIAL_TAU_S = 1.0
RADIUS = 12.0 * H / (2.0 * math.pi)
#: Phase-1 gates (obstacle_cube.GATES); wide bands.
CUBE_GATES = {"reattach": (0.8, 2.6), "separate": (0.2, 1.6), "leak": (None, 0.05)}


def _rotation_to(target: np.ndarray) -> np.ndarray:
    """A rotation taking unit vector ``target`` to (1, 0, 0)."""
    t = target / np.linalg.norm(target)
    x = np.array([1.0, 0.0, 0.0])
    v = np.cross(t, x)
    s = np.linalg.norm(v)
    c = float(np.dot(t, x))
    if s < 1e-15:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def sphere_mesh(level: int = 4, zoom: float = 1.0, radius: float = RADIUS):
    """The case mesh: refined point (if any) at lat 0, lon 0; angleEdge,
    fEdge = 0, deriv_two and the deformation weights filled in."""
    from woof.hex.graded_mesh import graded_sphere_mesh
    from woof.hex.transport import initialize_deriv_two

    mesh = graded_sphere_mesh(level=level, zoom=float(zoom), radius=float(radius))
    a = mesh.arrays
    fine = int(np.argmin(np.asarray(a["areaCell"], np.float64)))
    xyz = lambda p: np.stack([np.asarray(a["x" + p], np.float64), np.asarray(a["y" + p], np.float64),
                              np.asarray(a["z" + p], np.float64)], axis=1)
    rot = _rotation_to(xyz("Cell")[fine]) if zoom > 1.0 else np.eye(3)
    dtype = np.asarray(a["xCell"]).dtype
    for p in ("Cell", "Edge", "Vertex"):
        q = xyz(p) @ rot.T
        a["x" + p], a["y" + p], a["z" + p] = (q[:, i].astype(dtype) for i in range(3))
        u = q / np.linalg.norm(q, axis=1)[:, None]
        a["lat" + p] = np.arcsin(np.clip(u[:, 2], -1, 1)).astype(dtype)
        a["lon" + p] = np.arctan2(u[:, 1], u[:, 0]).astype(dtype)
    nc, ne, nv = (mesh.dimensions[k] for k in ("nCells", "nEdges", "nVertices"))
    mx = mesh.dimensions["maxEdges"]
    # The test sphere's verticesOnEdge order is arbitrary (238 of 480 edges
    # at level 2 run against k x n).  The vorticity takes the circulation
    # sign from that order, so orient every edge as MPAS does: the tangent
    # k x n runs from verticesOnEdge[0] to verticesOnEdge[1].
    voe = np.asarray(a["verticesOnEdge"])
    coe = np.asarray(a["cellsOnEdge"], np.int64)
    tangent = np.cross(xyz("Edge"), xyz("Cell")[coe[:, 1]] - xyz("Cell")[coe[:, 0]])
    vert = xyz("Vertex")
    flip = np.einsum("ij,ij->i", vert[voe[:, 1]] - vert[voe[:, 0]], tangent) < 0
    a["verticesOnEdge"] = np.where(flip[:, None], voe[:, ::-1], voe)
    normal, east, north = edge_frames(mesh)
    a["angleEdge"] = np.arctan2(np.sum(normal * north, 1), np.sum(normal * east, 1)).astype(dtype)
    a["fEdge"] = np.zeros(ne, dtype)
    a["fVertex"] = np.zeros(nv, dtype)
    a["meshDensity"] = (np.asarray(a["areaCell"], np.float64).min()
                        / np.asarray(a["areaCell"], np.float64)).astype(dtype)
    a["nominalMinDc"] = np.asarray(np.asarray(a["dcEdge"]).min(), dtype)
    a["defc_a"] = np.zeros((nc, mx), dtype)
    a["defc_b"] = np.zeros((nc, mx), dtype)
    weights, edges, count = trisk_weights(mesh)
    a["weightsOnEdge"] = weights.astype(dtype)
    a["edgesOnEdge"] = edges.astype(np.asarray(a["edgesOnEdge"]).dtype)
    a["nEdgesOnEdge"] = count.astype(np.asarray(a["nEdgesOnEdge"]).dtype)
    a["deriv_two"] = np.asarray(initialize_deriv_two(mesh), dtype)
    return mesh


def trisk_weights(mesh):
    """``(weightsOnEdge, edgesOnEdge, nEdgesOnEdge)`` by Thuburn et al.
    (2009) as MPAS-Tools forms them; the test sphere ships them as zeros,
    which removes the vorticity flux, the Coriolis term and the tangential
    wind from the dynamics.  Checked: ``v = sum w u`` gives a smooth wind's
    tangential component to 5 % at 642 cells, and
    ``w(e,e') dc_e/dv_e' = -w(e',e) dc_e'/dv_e`` to rounding."""
    a = mesh.arrays
    coe = np.asarray(a["cellsOnEdge"], np.int64)
    eoc = np.asarray(a["edgesOnCell"], np.int64)
    voc = np.asarray(a["verticesOnCell"], np.int64)
    neoc = np.asarray(a["nEdgesOnCell"], np.int64)
    cov = np.asarray(a["cellsOnVertex"], np.int64)
    kite = np.asarray(a["kiteAreasOnVertex"], np.float64)
    area = np.asarray(a["areaCell"], np.float64)
    dv = np.asarray(a["dvEdge"], np.float64)
    dc = np.asarray(a["dcEdge"], np.float64)
    ne, width = coe.shape[0], 2 * eoc.shape[1]
    weights = np.zeros((ne, width))
    edges = np.zeros((ne, width), np.int64)
    count = np.zeros(ne, np.int64)
    for e in range(ne):
        n = 0
        for side, sign in ((0, 1.0), (1, -1.0)):
            c = coe[e, side]
            k = neoc[c]
            j = int(np.flatnonzero(eoc[c, :k] == e)[0])
            r = 0.0
            for i in range(1, k):
                jj = (j + i) % k
                other = eoc[c, jj]
                vertex = voc[c, jj]
                r += kite[vertex, int(np.flatnonzero(cov[vertex] == c)[0])] / area[c]
                out = 1.0 if coe[other, 0] == c else -1.0
                weights[e, n] = sign * out * (0.5 - r) * dv[other] / dc[e]
                edges[e, n] = other
                n += 1
        count[e] = n
    return weights, edges, count


def edge_frames(mesh):
    """Unit edge normal (cellsOnEdge[0] -> [1]), local east and north."""
    a = mesh.arrays
    coe = np.asarray(a["cellsOnEdge"], np.int64)
    c = np.stack([np.asarray(a[k], np.float64) for k in ("xCell", "yCell", "zCell")], 1)
    m = np.stack([np.asarray(a[k], np.float64) for k in ("xEdge", "yEdge", "zEdge")], 1)
    m /= np.linalg.norm(m, axis=1)[:, None]
    n = c[coe[:, 1]] - c[coe[:, 0]]
    n -= np.sum(n * m, 1)[:, None] * m
    n /= np.linalg.norm(n, axis=1)[:, None]
    lat = np.arcsin(np.clip(m[:, 2], -1, 1))
    lon = np.arctan2(m[:, 1], m[:, 0])
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], 1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], 1)
    return n, east, north


#: The canyon's neutral potential temperature (K), obstacle_canyon's.
THETA_NEUTRAL = 300.0
STRATIFICATIONS = ("isothermal", "neutral")


def neutral_profile(z, theta=THETA_NEUTRAL):
    """``(exner, pressure, density)`` of a dry hydrostatic column of uniform
    potential temperature over 1000 hPa (MPAS's constants)."""
    exner = 1.0 - 9.80616 * np.asarray(z, np.float64) / (CP_DRY * theta)
    pressure = 1.0e5 * exner ** (CP_DRY / 287.0)
    return exner, pressure, pressure / (287.0 * theta * exner)


def _case_state(mesh, nz: int, ztop: float, stratification: str = "isothermal", n_scalars: int = 1):
    """Flat, hydrostatic and at rest on uniform levels: isothermal
    (make_synthetic_x1_case's 288 K, stably stratified: theta rises 0.98 K
    per 100 m) or neutral (uniform theta, as phase 1's cases)."""
    if stratification not in STRATIFICATIONS:
        raise ValueError(f"stratification {stratification!r} must be one of {STRATIFICATIONS}")
    import woof.hex.driver as hex_driver
    from woof.hex.vertical import build_vertical_grid

    def uniform(m, terrain, **kw):
        # MPAS init's w Rayleigh layer (dss) over the top 40 %: the lid
        # otherwise reflects the obstacle's waves back down.
        kw.update(scheme="specified", specified_zw=np.linspace(0.0, ztop, nz + 1),
                  xnutr=0.2, damping_start=0.6 * ztop)
        return build_vertical_grid(m, terrain, **kw)

    original = hex_driver.build_vertical_grid
    hex_driver.build_vertical_grid = uniform
    try:
        case = hex_driver.make_synthetic_x1_case(
            mesh, n_vert_levels=nz, ztop=ztop, perturbation_amplitude=0.0,
            wind_speed=0.0, n_scalars=n_scalars)
    finally:
        hex_driver.build_vertical_grid = original
    if stratification == "isothermal":
        return case
    zgrid = np.asarray(case.vertical_grid.zgrid, np.float64)
    exner, pressure, density = neutral_profile(0.5 * (zgrid[:-1] + zgrid[1:]))
    rho = density / np.asarray(case.vertical_grid.zz, np.float64)
    rho_theta = rho * THETA_NEUTRAL
    return replace(case, state=replace(case.state, rho=rho, rho_theta=rho_theta),
                   reference=replace(case.reference, rho_base=rho.copy(), rho_theta_base=rho_theta.copy(),
                                     pressure_base=pressure, exner_base=exner))


def _f32(record):
    from dataclasses import fields
    out = {}
    for f in fields(record):
        value = getattr(record, f.name)
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            out[f.name] = np.ascontiguousarray(value, np.float32)
    return replace(record, **out)


def mesh_radius(mesh) -> float:
    return float(mesh.attrs["sphere_radius"])


def build(level=4, zoom=1.0, *, nz=40, ztop=5 * H, dt=0.1, sub_steps=8,
          smagorinsky=True, radius=RADIUS, balanced=True, stratification="isothermal", kernel_cache=None,
          n_scalars=1, monotonic=False):
    """``(mesh, driver, frames)``: the resident driver with the solid-body
    wind ``U_REF cos(lat)`` everywhere.

    ``balanced`` sets the frame rotation to ``-U_REF / (2 R)``: the
    solid-body wind is then in gradient balance with a uniform pressure
    (``f u + u^2 tan(lat)/R = 0``), so air the ground or a building slows
    feels ``u (u - U_REF) sin(lat)/R`` rather than the whole cyclostrophic
    pressure gradient ``U_REF^2 sin(lat) cos(lat)/R`` (which otherwise drives
    a full-depth meridional circulation off the ground).  Both shrink
    as 1/R.

    ``stratification`` is ``"isothermal"`` (stable) or ``"neutral"``
    (:func:`_case_state`); ``n_scalars`` rows of scalars, all zero.

    ``monotonic`` is ``config_monotonic`` (MPAS's default is true; these cases carry no scalar, so they run
    the unlimited transport).  A case that puts a tracer in a row needs it on: the dycore lane zeroes negative
    mixing ratios after the transport (atm_srk3, as MPAS's physics builds do), so the unlimited scheme's
    undershoots next to a sharp plume come back as mass the row gains."""
    from woof.hex.config_v841 import V841DryDycoreConfig
    from woof.hex.cuda_driver import CudaDryDycoreDriver
    from woof.hex.driver import TerrainMetrics
    from woof.hex.dynamics_v841 import V841ReferenceWindProfiles
    from woof.hex.vertical import runtime_vertical_vectors

    mesh = sphere_mesh(level, zoom, radius=radius)
    if balanced:
        omega = -U_REF / (2.0 * radius)
        for name, lat in (("fEdge", "latEdge"), ("fVertex", "latVertex")):
            mesh.arrays[name] = (2.0 * omega * np.sin(np.asarray(mesh.arrays[lat], np.float64))
                                 ).astype(np.asarray(mesh.arrays[name]).dtype)
    nc, mx = mesh.dimensions["nCells"], mesh.dimensions["maxEdges"]
    case = _case_state(mesh, nz, ztop, stratification, n_scalars)
    normal, east, _ = edge_frames(mesh)
    lat_e = np.asarray(mesh.arrays["latEdge"], np.float64)
    pattern = np.sum(normal * east, 1) * np.cos(lat_e)
    coe = np.asarray(mesh.arrays["cellsOnEdge"], np.int64)
    rho = np.asarray(case.state.rho, np.float64)
    rho_edge = 0.5 * (rho[:, coe[:, 0]] + rho[:, coe[:, 1]])
    # Dry: the synthetic case's passive tracer (about 0.2) would be read as
    # water vapour by the moist dynamics coefficients.
    state = replace(case.state, rho_u=rho_edge * U_REF * pattern[None],
                    scalars=np.zeros_like(case.state.scalars))
    vertical = replace(case.vertical_grid, **runtime_vertical_vectors(case.vertical_grid))
    options = dict(config_dt=dt, config_number_of_sub_steps=sub_steps,
                   config_dynamics_split_steps=3, config_split_dynamics_transport=True,
                   config_monotonic=bool(monotonic), config_positive_definite=False,
                   config_apvm_upwinding=0.5, config_xnutr=0.2, config_zd=0.6 * ztop)
    if smagorinsky:
        options.update(config_horiz_mixing="2d_smagorinsky",
                       config_len_disp=float(np.sqrt(np.asarray(mesh.arrays["areaCell"]).min())))
    config = V841DryDycoreConfig(**options)
    config.validate()
    terrain = TerrainMetrics(np.zeros((nz + 1, nc, mx), np.float32),
                             np.zeros((nz + 1, nc, mx), np.float32))
    wind = V841ReferenceWindProfiles(np.zeros(nz, np.float32), np.zeros(nz, np.float32))
    kwargs = {} if kernel_cache is None else {"kernel_cache": kernel_cache}
    driver = CudaDryDycoreDriver.from_host(
        mesh, _f32(state), _f32(vertical), _f32(case.reference), config,
        terrain_metrics=terrain, reference_wind_profiles=wind, **kwargs)
    z_w = np.linspace(0.0, ztop, nz + 1)
    return mesh, driver, dict(pattern=pattern, coe=coe, z_w=z_w, normal=normal, east=east)


class Drive:
    """Holds the solid-body amplitude above 2H at ``U_REF`` (phase 1's
    constant-flow-rate drive): ``u += (U_REF - A) gain cos(lat) n.east``.

    With f = 0 the solid-body wind keeps its curvature acceleration; the
    pressure takes it up within the first acoustic adjustment (cyclostrophic
    balance, about rho U^2/2 = 15 Pa between equator and pole) and the flow
    stays steady to 0.01 m/s without obstacles.  Slowed air near the
    obstacle feels that pressure gradient unbalanced, about
    U^2 sin(lat) cos(lat)/R, or ``u (u - U) sin(lat)/R`` with ``build``'s
    balanced rotation.
    """

    def __init__(self, driver, mesh, frames, *, dt, height=H):
        cp = driver.cp
        self.cp = cp
        z_mass = 0.5 * (frames["z_w"][1:] + frames["z_w"][:-1])
        upper = np.flatnonzero(z_mass > 2 * height)
        if upper.size == 0:
            raise ValueError(f"no level above twice the building height {height:g} m to hold the drive")
        self.upper = cp.asarray(upper)
        a = mesh.arrays
        w = (np.asarray(a["dcEdge"], np.float64) * np.asarray(a["dvEdge"], np.float64)
             * (np.abs(np.asarray(a["latEdge"], np.float64)) < 0.5))
        p = frames["pattern"]
        self.p = cp.asarray(p.astype(np.float32))
        self.weight = cp.asarray((w * p / max(np.sum(w * p * p), 1e-30)).astype(np.float32))
        self.c0 = cp.asarray(frames["coe"][:, 0].astype(np.int32))
        self.c1 = cp.asarray(frames["coe"][:, 1].astype(np.int32))
        self.gain = np.float32(1.0 - math.exp(-dt / DRIVE_TAU_S))

    def enable_vertical_mixing(self, mesh, frames, *, dt, cs=0.18):
        """Phase 1's closure is 3-D Smagorinsky (km_opt = 3); the dry hex
        lane mixes only horizontally, and the walls' shear at the first
        levels then goes unstable at the grid scale.  This adds the vertical
        part, operator-split once per step on the edge normal winds:
        ``K = (cs D)^2 |du/dz|``, ``D = (area dz)^(1/3)``, zero flux at the
        ground (the wall law carries the ground stress) and at the lid."""
        cp = self.cp
        z_w = np.asarray(frames["z_w"], np.float64)
        dz = np.diff(z_w)
        dzu = 0.5 * (dz[1:] + dz[:-1])
        a = mesh.arrays
        area = 0.5 * (np.asarray(a["areaCell"], np.float64)[frames["coe"][:, 0]]
                      + np.asarray(a["areaCell"], np.float64)[frames["coe"][:, 1]])
        length = cs * np.cbrt(area[None, :] * dzu[:, None])            # (nlev-1, ne)
        self.mix_l2 = cp.asarray((length * length).astype(np.float32))
        self.mix_rdzu = cp.asarray((1.0 / dzu).astype(np.float32))[:, None]
        self.mix_dt_rdz = cp.asarray((dt / dz).astype(np.float32))[:, None]
        # Explicit stability: K dt / dz^2 <= 0.4, the cap a few cells ever reach.
        self.mix_kmax = np.float32(0.4 * float(dz.min()) ** 2 / dt)

    def mix(self, driver):
        cp = self.cp
        u = driver.atmosphere.saved.normal_velocity
        shear = (u[1:] - u[:-1]) * self.mix_rdzu
        k = cp.minimum(self.mix_l2 * cp.abs(shear), self.mix_kmax)
        flux = k * shear                                             # at interior interfaces
        change = cp.zeros_like(u)
        change[:-1] += flux
        change[1:] -= flux
        change *= self.mix_dt_rdz
        rho = driver.atmosphere.state.rho
        rho_edge = cp.float32(0.5) * (rho[:, self.c0] + rho[:, self.c1])
        u += change
        driver.atmosphere.state.rho_u += rho_edge * change

    def enable_axial_hold(self, mesh, frames, *, dt, tau_s=AXIAL_TAU_S):
        """Relax the wind along the street (northward) to zero over ``tau_s``:
        phase 1's four identical rows have none.  Left free, the sphere sends air along the street from both
        sides to the equator, where it rises across the whole street."""
        cp = self.cp
        slot, pinv = cell_wind_operator(mesh)
        _, _, north = edge_frames(mesh)
        self.axial = dict(slot=cp.asarray(slot), pinv=cp.asarray(pinv[:, 1].astype(np.float32)),
                          north=cp.asarray(np.sum(frames["normal"] * north, 1).astype(np.float32)),
                          gain=np.float32(-0.5 * (1.0 - math.exp(-dt / tau_s))))

    def stop_axial(self, driver):
        cp, a = self.cp, self.axial
        u = driver.atmosphere.saved.normal_velocity
        v = cp.einsum("cm,lcm->lc", a["pinv"], u[:, a["slot"]])
        change = a["gain"] * (v[:, self.c0] + v[:, self.c1]) * a["north"]
        rho = driver.atmosphere.state.rho
        u += change
        driver.atmosphere.state.rho_u += cp.float32(0.5) * (rho[:, self.c0] + rho[:, self.c1]) * change

    def amplitude(self, u):
        return float(self.cp.mean(u[self.upper] @ self.weight))

    def __call__(self, driver):
        cp = self.cp
        if getattr(self, "mix_l2", None) is not None:
            self.mix(driver)
        if getattr(self, "axial", None) is not None:
            self.stop_axial(driver)
        u = driver.atmosphere.saved.normal_velocity
        delta = np.float32((U_REF - self.amplitude(u)) * self.gain)
        if delta == 0:
            return
        rho = driver.atmosphere.state.rho
        rho_edge = cp.float32(0.5) * (rho[:, self.c0] + rho[:, self.c1])
        u += delta * self.p[None]
        driver.atmosphere.state.rho_u += rho_edge * (delta * self.p[None])


def cell_wind_operator(mesh):
    """Per-cell least-squares (east, north) from the cell's edge normals."""
    a = mesh.arrays
    normal, east, north = edge_frames(mesh)
    ne_, nn_ = np.sum(normal * east, 1), np.sum(normal * north, 1)
    eoc = np.asarray(a["edgesOnCell"], np.int64)
    count = np.asarray(a["nEdgesOnCell"], np.int64)
    used = np.arange(eoc.shape[1])[None] < count[:, None]
    slot = np.where(used, eoc, 0)
    A = np.stack([ne_[slot], nn_[slot]], -1) * used[..., None]      # (nc, m, 2)
    pinv = np.linalg.pinv(A)                                         # (nc, 2, m)
    return slot, pinv


def cell_winds(u, slot, pinv):
    """(nlev, nc, 2) east/north cell winds from edge normal winds (nlev, ne)."""
    return np.einsum("cjm,lcm->lcj", pinv, u[:, slot])


def cube_morphology(mesh, *, origin=(0.0, 0.0)):
    """One H-cube centred at lat 0, lon 0 (the plane origin) as a hex
    product, aggregated through VoronoiGrid."""
    from woof.static.buildings import VoronoiGrid, aggregate, block_raster
    grid = VoronoiGrid.from_mesh(mesh, plane_origin=origin)
    span = 3.0 * H
    raster = block_raster(1, 1, span, span, [(span / 2 - H / 2, span / 2 + H / 2,
                                              span / 2 - H / 2, span / 2 + H / 2, H)],
                          resolution=H / 40)
    shifted = type(raster)(raster.height, raster.x0 - span / 2, raster.y0 - span / 2,
                           raster.px, raster.py, None)
    return aggregate([shifted], grid)


def canyon_morphology(mesh, *, width=H, building=H, height=H, lat_extent=60.0):
    """Street canyons: bars of ``building`` metres (along the equator) every
    ``width + building``, spanning |lat| < lat_extent, as solid cells by
    centre (a hex product with no porous drag)."""
    from woof.static.buildings import BuildingMorphology, mesh_identity
    a = mesh.arrays
    nc = int(np.asarray(a["areaCell"]).size)
    lon = np.asarray(a["lonCell"], np.float64)
    lat = np.asarray(a["latCell"], np.float64)
    period = width + building
    if lat_extent > 0:
        bars = 2.0 * math.pi * mesh_radius(mesh) / period
        if abs(bars - round(bars)) > 1e-6:
            raise ValueError(f"the equator ({2.0 * math.pi * mesh_radius(mesh):g} m) is not a whole "
                             f"number of {period:g} m periods; the longitude seam would split a bar")
    x = np.mod(lon * mesh_radius(mesh), period)
    built = (x >= width) & (np.abs(np.degrees(lat)) < lat_extent)
    one = lambda v: np.asarray(v, np.float32)[None]
    hist = np.zeros((1, 1, nc), np.float32)
    hist[0, 0] = built
    hbin = np.full((1, 1, nc), height, np.float32)
    zero = one(np.zeros(nc))
    return BuildingMorphology(
        sampled_area=one(np.asarray(a["areaCell"])), lambda_p=one(built),
        mean_height=one(built * height), std_height=zero, lambda_b=one(built),
        frontal_x=zero, frontal_y=zero, frontal_d45=zero, frontal_d135=zero,
        hi=np.zeros((15, 1, nc), np.float32), bldg_hist=hist, bldg_hbin=hbin,
        bin_edges=np.array([0.0, 400.0]),
        receipt=dict(mesh_identity=mesh_identity(a["latCell"], a["lonCell"], a["areaCell"])))


def _crossings(x, u, x_lee, x_wind):
    order = np.argsort(x)
    x, u = x[order], u[order]
    behind = x > x_lee
    reattach = np.nan
    xs, us = x[behind], u[behind]
    for n in range(1, xs.size):
        if us[n - 1] < 0.0 <= us[n]:
            frac = -us[n - 1] / (us[n] - us[n - 1])
            reattach = xs[n - 1] + frac * (xs[n] - xs[n - 1]) - x_lee
            break
    ahead = (x < x_wind) & (x > x_wind - 2.0 * H) & (u < 0.0)
    separate = x_wind - float(x[ahead].min()) if ahead.any() else np.nan
    return reattach / H, separate / H


def vortex(section, z_w, height):
    """``(x, z, psi, ref)`` of a street section ``(nlev, nbins)`` of the wind
    across it: the streamfunction's minimum below the roofs (fractions of the
    street's width and of ``height``), its depth over ``ref height`` and the
    wind at 2 ``height``.  No air going back anywhere: ``(None, None, None,
    ref)``.  A vortex centred in the roof layer has reverse flow at every
    level below it; it counts here, though ``vortices`` is then 0."""
    z_mass = 0.5 * (z_w[1:] + z_w[:-1])
    ref = float(section[(z_mass > 1.9 * height) & (z_mass < 2.1 * height)].mean())
    psi = np.cumsum(section * np.diff(z_w)[:, None], axis=0)[z_mass < height]
    k, i = np.unravel_index(np.argmin(psi), psi.shape)
    if not psi[k, i] < 0.0:
        return None, None, None, ref
    return (float((i + 0.5) / section.shape[1]), float(z_mass[k] / height),
            float(-psi[k, i] / (ref * height)), ref)


def last_bit(values, seed: int):
    """``values`` (float32) with a random tenth moved up by one last bit."""
    pick = np.random.default_rng(seed).random(values.shape) < 0.1
    return np.where(pick, np.nextafter(values, np.float32(np.inf)), values).astype(values.dtype)


def _sample_steps(n_total, n_avg, every=10):
    if not 1 <= n_avg <= n_total:
        raise ValueError("the averaging window must hold at least one step of the run")
    return set(range(n_total - n_avg, n_total, every))


def run_cube(*, level=4, zoom=1.0, minutes=15.0, average_minutes=6.0, dt=0.1,
             sub_steps=8, nz=40, obstacles=True, radius=RADIUS, balanced=True,
             vertical_mixing=True, report=None) -> dict:
    """The cube benchmark; returns phase 1's metrics."""
    import time

    from woof.hex import obstacles as hex_obstacles

    mesh, driver, frames = build(level, zoom, nz=nz, dt=dt, sub_steps=sub_steps,
                                 radius=radius, balanced=balanced)
    settings = hex_obstacles.ObstacleSettings()
    receipt = None
    if obstacles:
        receipt = hex_obstacles.attach(driver, settings, cube_morphology(mesh), ground_wall=True)
    else:
        # The ground alone, so the with/without pair differs only by the cube.
        empty = canyon_morphology(mesh, lat_extent=-1.0)
        receipt = hex_obstacles.attach(driver, settings, empty, ground_wall=True)
    drive = Drive(driver, mesh, frames, dt=dt)
    if vertical_mixing:
        drive.enable_vertical_mixing(mesh, frames, dt=dt)
    slot, pinv = cell_wind_operator(mesh)
    a = mesh.arrays
    lat = np.asarray(a["latCell"], np.float64)
    lon = np.asarray(a["lonCell"], np.float64)
    x = lon * mesh_radius(mesh)
    y = lat * mesh_radius(mesh)
    spacing = float(np.sqrt(np.asarray(a["areaCell"], np.float64)[
        (np.abs(x) < 3 * H) & (np.abs(y) < 3 * H)].mean()))
    centre = np.flatnonzero((np.abs(y) < 0.6 * spacing) & (np.abs(x) < 6 * H))
    z_mass = 0.5 * (frames["z_w"][1:] + frames["z_w"][:-1])
    k_cube = int(np.searchsorted(z_mass, H))
    inside = np.flatnonzero((np.abs(x) < 0.5 * H - spacing) & (np.abs(y) < 0.5 * H - spacing))
    ref_levels = (z_mass > 1.9 * H) & (z_mass < 2.1 * H)
    if not ref_levels.any():
        raise ValueError("no mass level between 1.9 H and 2.1 H to take the reference wind from")
    n_total = int(round(minutes * 60.0 / dt))
    n_avg = int(round(average_minutes * 60.0 / dt))
    sampled = _sample_steps(n_total, n_avg)
    cp = driver.cp
    floor = np.zeros(centre.size)
    ref = 0.0
    leak = np.zeros(2)
    started = time.perf_counter()
    for step in range(n_total):
        driver.atmosphere = driver.step_device().atmosphere
        drive(driver)
        if step in sampled:
            u = cp.asnumpy(driver.atmosphere.saved.normal_velocity).astype(np.float64)
            winds = cell_winds(u, slot, pinv)
            floor += winds[0, centre, 0]
            ref += float(np.mean(winds[ref_levels][:, centre, 0]))
            if inside.size and obstacles:
                core = winds[:k_cube][:, inside]
                leak += (float(np.mean(np.sum(core * core, -1))), 1.0)
        if report is not None and step % 1000 == 0:
            report(step, time.perf_counter() - started)
    seconds = time.perf_counter() - started
    floor /= len(sampled)
    ref /= len(sampled)
    nan = not bool(cp.all(cp.isfinite(driver.atmosphere.saved.normal_velocity)))
    reattach, separate = _crossings(x[centre], floor / ref, 0.5 * H, -0.5 * H)
    return dict(reattach=float(reattach), separate=float(separate),
                leak=float(np.sqrt(leak[0] / leak[1])) / ref if leak[1] else float("nan"),
                u_ref=ref, nan=nan, cells=int(lat.size), spacing_m=spacing,
                floor_x=(x[centre] / H).tolist(), floor_u=(floor / ref).tolist(),
                seconds=seconds, steps=n_total, obstacles=receipt,
                state_sha256=_state_sha256(driver))


#: run_canyon's heatable walls: the facade a street cell sees to its west
#: (the upstream bar's lee face) or east (the downstream bar's windward face).
HEX_HEAT_WALLS = {"leeward": (-1,), "windward": (1,), "walls": (-1, 1)}


def heat_walls(driver, mesh, heat: str, delta_t: float):
    """Hold the ``heat`` walls of the attached obstacles ``delta_t`` K above
    the air beside them (its initial temperature) and switch every other
    surface (the other wall, the roofs) off; returns the heated cells' Exner
    function (host, float64) and gives the kernel a flux buffer."""
    cp = driver.cp
    obs = driver.obstacles
    heat_cells = obs.heat
    nlev, _, nc, max_edges = obs.shape
    a = mesh.arrays
    lon = np.asarray(a["lonCell"], np.float64)
    coe = np.asarray(a["cellsOnEdge"], np.int64)
    eoc = cp.asnumpy(obs.edges_on_cell).astype(np.int64)
    flat = cp.asnumpy(heat_cells.cell).astype(np.int64)
    c = flat % nc
    atm = driver.atmosphere
    theta = cp.asnumpy(atm.saved.theta_m).astype(np.float64).ravel()[flat]
    exner = cp.asnumpy(atm.saved.exner).astype(np.float64).ravel()[flat]
    ts = cp.asnumpy(heat_cells.ts)
    out = np.zeros_like(ts)
    for s in range(max_edges):
        on = ts[:, s] > 0
        edge = eoc[c, s]
        other = np.where(coe[edge, 0] == c, coe[edge, 1], coe[edge, 0])
        side = np.sign(np.angle(np.exp(1j * (lon[np.clip(other, 0, None)] - lon[c]))))
        pick = on & np.isin(side, HEX_HEAT_WALLS[heat])
        out[pick, s] = (theta[pick] * exner[pick] + delta_t).astype(np.float32)
    heat_cells.ts = cp.asarray(out)
    heat_cells.flux_out = cp.zeros(out.shape, cp.float32)
    return exner


def _theta_content(driver, mesh, z_w) -> float:
    """The domain's mass-weighted potential temperature (K kg): rho_d =
    rho_zz zz on each cell layer (dry: theta_m = theta)."""
    cp = driver.cp
    atm = driver.atmosphere
    volume = (np.diff(np.asarray(z_w, np.float64)).reshape(-1, 1)
              * np.asarray(mesh.arrays["areaCell"], np.float64)[None])
    zz = cp.asnumpy(atm.vertical.zz).astype(np.float64)
    return float((cp.asnumpy(atm.state.rho_theta).astype(np.float64) * zz * volume).sum())


def _surface_theta_watts(driver, mesh) -> float:
    """The surfaces' heat into the air at the kernel's last stage (theta
    units, W): -sum(sf A), A = aov times the cell layer's volume."""
    cp = driver.cp
    obs = driver.obstacles
    heat_cells = obs.heat
    nc = obs.shape[2]
    flat = cp.asnumpy(heat_cells.cell).astype(np.int64)
    area = np.asarray(mesh.arrays["areaCell"], np.float64)[flat % nc]
    volume = area * cp.asnumpy(heat_cells.dz).astype(np.float64)
    sf = cp.asnumpy(heat_cells.flux_out).astype(np.float64)
    aov = cp.asnumpy(heat_cells.aov).astype(np.float64)
    return float(-(sf * aov * volume[:, None]).sum())


def run_canyon(*, level=4, zoom=1.0, minutes=10.0, average_minutes=4.0, dt=0.1,
               sub_steps=8, nz=40, aspect=1.0, radius=RADIUS, balanced=True,
               vertical_mixing=True, lat_extent=88.0, report=None,
               heat: str | None = None, delta_t: float = 10.0,
               stratification: str = "neutral", hold_axial: bool = True, band_degrees: float = 30.0,
               seed: int = 0) -> dict:
    """The street canyon; metrics as obstacle_canyon (vortices, floor/roof
    wind, vortex centre) from the equatorial band.  The bars run to |lat| <
    ``lat_extent``; bars that stop at 60 degrees leave the street open at both
    ends and the air takes the way round (a uniform -0.2 U(2H) back-flow, no
    vortex, at 2.7 m and at 1.3 m), so the default runs them almost pole to
    pole, the closed analogue of phase 1's periodic 2-D canyon.

    ``stratification`` is ``"neutral"`` as on the WRF route, or
    ``"isothermal"`` (theta rises 0.2 K over the roof height).
    ``hold_axial`` holds the wind along the street at zero
    (:meth:`Drive.enable_axial_hold`), as in phase 1's four identical rows;
    without it air enters the street along its axis and rises near the
    equator, and the unheated street has hardly a vortex.  ``circulation``
    and ``upflow`` (:func:`woof.verify.cases.obstacle_canyon.street_circulation`)
    tell the two apart; ``vortex_psi`` does not.
    The section is the mean of the streets at |lat| < ``band_degrees``.  The
    flow still varies with latitude, widely once a wall is heated, so one row
    of cells at the equator is no measure of the case: ``circulation_rows``
    gives five equal latitude bands and ``circulation_minutes`` each minute.
    ``seed`` other than 0 moves a tenth of the starting edge momenta by
    their last bit.
    ``vortex_psi_minutes`` is the vortex strength in each minute of the run.

    ``heat`` (``"leeward"``, ``"windward"`` or ``"walls"``) turns on
    obstacle_heat_opt = 1 with those walls ``delta_t`` K above the air
    beside them, as obstacle_canyon does on the WRF route, and adds
    ``wall_flux_w_m2`` (real heat, hc (T_s - T), mean over the heated faces
    and the averaging window), ``canyon_theta_rise`` (K, street cells below
    the roofs in the band) and the budget: ``budget_air_j`` (cp times the
    change of the domain's theta content), ``budget_surface_j`` (the
    surfaces' heat in the same units: each dynamics subcycle's last RK
    stage's power times that subcycle's step, summed over the steps) and
    ``budget_closure`` their ratio."""
    import time

    from woof.hex import obstacles as hex_obstacles
    from woof.verify.cases.obstacle_canyon import street_circulation

    height = aspect * H
    mesh, driver, frames = build(level, zoom, nz=nz, ztop=5 * height, dt=dt, sub_steps=sub_steps,
                                 radius=radius, balanced=balanced, stratification=stratification)
    if seed:
        momentum = driver.atmosphere.state.rho_u
        momentum[...] = driver.cp.asarray(last_bit(driver.cp.asnumpy(momentum), seed))
    settings = hex_obstacles.ObstacleSettings()
    if heat is not None:
        # The settings need both temperatures; heat_walls then holds only
        # the named walls, at the air's own temperature plus delta_t.
        settings = hex_obstacles.ObstacleSettings(obstacle_heat_opt=1, obstacle_wall_temperature=300.0,
                                                  obstacle_roof_temperature=300.0)
    receipt = hex_obstacles.attach(driver, settings,
                                   canyon_morphology(mesh, height=height, lat_extent=lat_extent),
                                   ground_wall=True)
    if heat is not None:
        exner = heat_walls(driver, mesh, heat, delta_t)
        content0 = _theta_content(driver, mesh, frames["z_w"])
        theta0 = driver.cp.asnumpy(driver.atmosphere.saved.theta_m).astype(np.float64)
        surface = 0.0
        flux_sum = 0.0
        # Each dynamics subcycle's last RK stage advances the state with that stage's tendency over the
        # subcycle's step: record every launch's surface power and step, and integrate the last stage of each.
        launches = []
        apply_heat = driver.obstacles.apply_heat

        def recorded_heat(*args, dt, **kwargs):
            apply_heat(*args, dt=dt, **kwargs)
            launches.append((_surface_theta_watts(driver, mesh), float(dt)))

        driver.obstacles.apply_heat = recorded_heat
        split = int(driver.config.config_dynamics_split_steps)
    drive = Drive(driver, mesh, frames, dt=dt, height=height)
    if vertical_mixing:
        drive.enable_vertical_mixing(mesh, frames, dt=dt)
    if hold_axial:
        drive.enable_axial_hold(mesh, frames, dt=dt)
    slot, pinv = cell_wind_operator(mesh)
    a = mesh.arrays
    lat = np.asarray(a["latCell"], np.float64)
    lon = np.asarray(a["lonCell"], np.float64)
    y = lat * mesh_radius(mesh)
    period = 2 * H
    xs = np.mod(lon * mesh_radius(mesh), period)
    spacing = float(np.sqrt(np.asarray(a["areaCell"], np.float64).mean()))
    half = max(math.radians(band_degrees) * mesh_radius(mesh), 0.75 * spacing)
    band = np.flatnonzero(np.abs(y) < half)
    street = band[xs[band] < H]
    z_w = frames["z_w"]
    z_mass = 0.5 * (z_w[1:] + z_w[:-1])
    n_total = int(round(minutes * 60.0 / dt))
    sampled = _sample_steps(n_total, int(round(average_minutes * 60.0 / dt)))
    cp = driver.cp
    nbins = 10
    bins = np.minimum((xs[street] / H * nbins).astype(int), nbins - 1)
    rows = np.minimum(((y[street] + half) / (2.0 * half) * LATITUDE_ROWS).astype(int), LATITUDE_ROWS - 1)
    # Cell weights of each (row, bin) mean; a bin no cell of the row falls in is left at zero.
    share = np.zeros((LATITUDE_ROWS, nbins, street.size))
    share[rows, bins, np.arange(street.size)] = 1.0
    share /= np.maximum(share.sum(axis=2, keepdims=True), 1.0)
    whole = np.zeros((nbins, street.size))
    whole[bins, np.arange(street.size)] = 1.0
    whole /= np.maximum(whole.sum(axis=1, keepdims=True), 1.0)
    # Sums over the averaging window and over the running minute, on the street's cells.
    u_sum, w_sum = np.zeros((nz, street.size)), np.zeros((nz + 1, street.size))
    u_minute, w_minute = np.zeros_like(u_sum), np.zeros_like(w_sum)
    per_minute = max(int(round(60.0 / dt)), 1)
    psi_minutes, circulation_minutes = [], []
    started = time.perf_counter()
    for step in range(n_total):
        driver.atmosphere = driver.step_device().atmosphere
        drive(driver)
        if heat is not None:
            stages = len(launches) // split
            if stages * split != len(launches) or stages == 0:
                raise RuntimeError(f"{len(launches)} heat launches in a step of {split} dynamics subcycles")
            surface += sum(power * step_dt for power, step_dt in launches[stages - 1::stages])
            launches.clear()
            if step in sampled:
                sf = cp.asnumpy(driver.obstacles.heat.flux_out).astype(np.float64)
                on = cp.asnumpy(driver.obstacles.heat.ts) > 0
                # Real heat: -pi sf = hc (T_s - T), W m-2 per surface.
                flux_sum += float((-sf * exner[:, None])[on].mean())
        if step in sampled or step % 10 == 0:
            u = cp.asnumpy(driver.atmosphere.saved.normal_velocity).astype(np.float64)
            east = np.einsum("cm,lcm->lc", pinv[street, 0], u[:, slot[street]])
            rho = cp.asnumpy(driver.atmosphere.state.rho)[:, street].astype(np.float64)
            w = cp.asnumpy(driver.atmosphere.state.rho_w)[:, street].astype(np.float64)
            w[1:-1] /= 0.5 * (rho[1:] + rho[:-1])          # flat ground: zz = 1
            if step in sampled:
                u_sum += east
                w_sum += w
            if step % 10 == 0:
                u_minute += east
                w_minute += w
        if (step + 1) % per_minute == 0:
            psi_minutes.append(vortex(u_minute @ whole.T, z_w, height)[2])
            u_mean, w_mean = u_minute @ whole.T, w_minute @ whole.T
            circulation_minutes.append(street_circulation(
                u_mean, w_mean, z_w, height, H, vortex(u_mean, z_w, height)[3])[0])
            u_minute[:] = 0.0
            w_minute[:] = 0.0
        if report is not None and step % 1000 == 0:
            report(step, time.perf_counter() - started)
    seconds = time.perf_counter() - started
    u_sum /= len(sampled)
    w_sum /= len(sampled)
    u_bins, w_bins = u_sum @ whole.T, w_sum @ whole.T
    vortex_x, vortex_z, vortex_psi, ref = vortex(u_bins, z_w, height)
    circulation, upflow = street_circulation(u_bins, w_bins, z_w, height, H, ref)
    circulation_rows = [street_circulation(u_sum @ row.T, w_sum @ row.T, z_w, height, H, ref)[0]
                        for row in share]
    in_canyon = z_mass < height
    centre_col = nbins // 2
    column = u_bins[in_canyon, centre_col]
    vortices = int(np.count_nonzero(np.diff(np.sign(column)) != 0))
    roof = int(np.argmin(np.abs(z_mass - height)))
    heated = {}
    if heat is not None:
        air = float(CP_DRY) * (_theta_content(driver, mesh, z_w) - content0)
        theta = cp.asnumpy(driver.atmosphere.saved.theta_m).astype(np.float64)
        below = np.flatnonzero(z_mass < height)
        heated = dict(heat=heat, delta_t=delta_t, wall_flux_w_m2=flux_sum / max(len(sampled), 1),
                      canyon_theta_rise=float((theta - theta0)[np.ix_(below, street)].mean()),
                      budget_air_j=air, budget_surface_j=surface,
                      budget_closure=air / surface if surface else float("nan"))
    return dict(vortex_x=vortex_x, vortex_z=vortex_z, vortex_psi=vortex_psi,
                circulation=circulation, upflow=upflow, circulation_rows=circulation_rows,
                circulation_minutes=circulation_minutes, band_degrees=float(band_degrees), hold_axial=bool(hold_axial),
                vortex_psi_minutes=psi_minutes, stratification=stratification, seed=seed, **heated,
                floor_u=float(u_bins[0, centre_col] / ref), roof_u=float(u_bins[roof, centre_col] / ref),
                vortices=vortices,
                centre_u=(column / ref).tolist(), u_ref=ref, cells=int(lat.size),
                spacing_m=spacing, seconds=seconds, steps=n_total, obstacles=receipt,
                nan=not bool(cp.all(cp.isfinite(driver.atmosphere.saved.normal_velocity))),
                u_section=(u_bins / ref).tolist(), z=(z_mass / height).tolist(),
                state_sha256=_state_sha256(driver))


def _state_sha256(driver) -> str:
    import hashlib
    cp = driver.cp
    h = hashlib.sha256()
    s = driver.atmosphere.state
    for name in ("rho", "rho_theta", "rho_u", "rho_w"):
        h.update(cp.asnumpy(getattr(s, name)).tobytes())
    return h.hexdigest()


__all__ = ["CUBE_GATES", "Drive", "HEX_HEAT_WALLS", "build", "canyon_morphology", "cube_morphology",
           "heat_walls", "run_canyon", "run_cube", "sphere_mesh"]
