"""Facet energy balance on resolved obstacles (``obstacle_heat_opt = 2``).

woof's own option, beyond WRF parity (WRF has no resolved-building surface
energy balance), so exact mode refuses it and correct mode runs it.  With
``obstacle_heat_opt = 1`` the obstacles' surfaces are held at fixed
temperatures; here each surface is a *facet* with a live temperature:

* a skin node and a slab of :data:`LAYERS` equal layers behind it
  (:data:`NODES` nodes, the last the inside surface), from the facet's
  material (:data:`MATERIALS`): thickness, conductivity and volumetric heat
  capacity, albedo and emissivity;
* the air side is the Louis (1979) wall function: on roofs BEP+BEM's
  ``flux_flat`` with its stability functions (the law
  ``obstacle_heat_opt = 1`` uses there), on facades the same law neutral,
  from the wind along the wall, over half the wall-normal spacing;
* the inside surface exchanges heat with indoor air held at
  ``obstacle_indoor_temperature`` through the ISO 6946 interior surface
  coefficient (:data:`INDOOR_COEFFICIENT`);
* conduction is a backward-Euler step once per model step, after the last
  RK stage, with that stage's air-side fluxes: the ones the air took over
  the step, so the heat the air gains is the heat the facets give up.

The temperatures are float32 pairs (``t_hi + t_lo``): a step's increment is
usually far below one float32 word of 300 K.  The surface's shortwave and
longwave terms enter the same step (``q_sw``, ``lw_in``): the longwave a
facet receives from the sky and the ground through its view factors, and
its emission to them (the walls it sees are taken at its own temperature).

Checkpoints carry the facets as records keyed by face, ``(global mass-cell
index) * 5 + slot`` with the slots of :data:`woof.core.obstacles.HEAT_FACES`,
sorted by key.  The key names a face of the whole domain, not a rank's
window, so records written by any rank layout gather into the same arrays
(:func:`gather`) and a resume installs them by key.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from woof.core.device_cache import cuda_cache

#: Slab layers behind every facet, and its temperature nodes (skin first).
LAYERS = 4
NODES = LAYERS + 1
SLOTS = 5
_BLOCK = 128


@dataclass(frozen=True)
class Material:
    """One facet material: slab thickness (m), thermal conductivity
    (W m-1 K-1), volumetric heat capacity (J m-3 K-1), shortwave albedo and
    longwave emissivity."""

    thickness: float
    conductivity: float
    heat_capacity: float
    albedo: float
    emissivity: float


#: The materials table.  Conductivity and heat capacity are the dry values
#: of Oke (1987, Boundary Layer Climates, 2nd ed., table of the thermal
#: properties of natural and urban materials); albedo and emissivity are
#: mid-range values from the same book's table of urban radiative
#: properties.  Thicknesses are typical single-leaf walls and roof decks.
MATERIALS = {
    "concrete": Material(0.30, 1.51, 2.11e6, 0.25, 0.90),
    "brick": Material(0.25, 0.83, 1.37e6, 0.30, 0.90),
    "stone": Material(0.30, 2.19, 2.25e6, 0.35, 0.90),
    "asphalt": Material(0.10, 0.75, 1.94e6, 0.10, 0.95),
    "wood": Material(0.10, 0.19, 0.84e6, 0.30, 0.90),
}
#: What an unset ``obstacle_wall_material`` / ``obstacle_roof_material``
#: takes.
DEFAULT_MATERIAL = "concrete"

#: Inside-surface heat transfer coefficients (W m-2 K-1): the reciprocal of
#: ISO 6946's interior surface resistances, 0.13 m2 K W-1 for walls
#: (horizontal heat flow) and 0.10 for roofs (heat flow upward).
INDOOR_COEFFICIENT = {"wall": 1.0 / 0.13, "roof": 1.0 / 0.10}

#: Stefan-Boltzmann (W m-2 K-4), the kernel's OBF_SIGMA.
SIGMA = 5.67e-8
#: The view-factor rays per facet: cosine-weighted rings about the facet's
#: normal, each ring split into equal azimuths (equal weights).
SKY_RINGS = 16
SKY_AZIMUTHS = 32
#: A facet's unit normal per slot (into the air), grid frame.
NORMALS = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])


def sky_directions(rings: int = SKY_RINGS, azimuths: int = SKY_AZIMUTHS) -> np.ndarray:
    """``(5, rings * azimuths, 3)``: per slot, the equal-weight directions of
    a cosine-weighted hemisphere about its normal (sin(theta) =
    sqrt((r + 1/2) / rings), azimuth (a + 1/2) 2 pi / azimuths).  A facade's
    first tangent is vertical, so its set is symmetric up and down."""
    r = (np.arange(rings) + 0.5) / rings
    sin_t, cos_t = np.sqrt(r), np.sqrt(1.0 - r)
    phi = (np.arange(azimuths) + 0.5) * 2.0 * np.pi / azimuths
    out = np.zeros((5, rings * azimuths, 3))
    for slot, n in enumerate(NORMALS):
        t1 = np.array([0.0, 0.0, 1.0]) if slot < 4 else np.array([1.0, 0.0, 0.0])
        t2 = np.cross(n, t1)
        d = (cos_t[:, None, None] * n
             + sin_t[:, None, None] * (np.cos(phi)[None, :, None] * t1
                                       + np.sin(phi)[None, :, None] * t2))
        out[slot] = d.reshape(-1, 3)
    return out


#: The arrays a checkpoint carries per face, beside ``key``.
RECORDS = ("t_hi", "t_lo")
#: The checkpoint's member namespace and header key.
NAMESPACE = "facets/"
HEADER_KEY = "obstacle_facets"


def material(name: str) -> Material:
    return MATERIALS[name or DEFAULT_MATERIAL]


@dataclass
class Facets:
    """One domain's facets (host arrays are the truth until :meth:`upload`).

    ``key`` (int64, sorted) and ``slot`` per facet; ``slot_face`` the facet
    index of each heated cell's five slots (-1 where none), in the order of
    the heat-cell list it was built from.  ``t_hi``/``t_lo`` ``(n, NODES)``
    the temperature pair (K).  The rest are per-facet properties.
    """

    key: np.ndarray
    slot: np.ndarray
    slot_face: np.ndarray
    t_hi: np.ndarray
    t_lo: np.ndarray
    thickness: np.ndarray
    conductivity: np.ndarray
    heat_capacity: np.ndarray
    albedo: np.ndarray
    emissivity: np.ndarray
    h_in: np.ndarray
    indoor_temperature: float
    receipt: dict = field(default_factory=dict)
    device: dict | None = None
    #: The facets a split run's window owns (all of a resident domain's).
    owned: np.ndarray | None = None
    #: The ray geometry (:func:`attach_geometry`): each facet's centre (m,
    #: grid frame, z above ground) and its air cell's column.
    origin: np.ndarray | None = None
    column: np.ndarray | None = None
    rays: dict | None = None
    #: Each facet's view factors of the sky and the ground (the rest is
    #: other walls), from :data:`SKY_RINGS` x :data:`SKY_AZIMUTHS` rays.
    f_sky: np.ndarray | None = None
    f_ground: np.ndarray | None = None
    #: A prescribed sun for idealised runs without radiation:
    #: ``dict(direction=(x, y, z) grid frame, direct_horizontal=W m-2,
    #: diffuse=W m-2, ground_albedo=...)``; None reads the physics driver.
    sun_override: dict | None = None
    #: A prescribed longwave for idealised runs without radiation:
    #: ``dict(sky=W m-2, ground_temperature=K, ground_emissivity=...)``;
    #: None reads the physics driver (GLW, TSK, EMISS).
    lw_override: dict | None = None
    #: The radiation period whose sun ``q_sw`` holds (not checkpointed: a
    #: resume recomputes it from the same held fields and time).
    sun_period: object = None

    @property
    def count(self) -> int:
        return int(self.key.size)

    def records(self) -> dict:
        """The checkpoint's per-face arrays, from the device when uploaded."""
        out = {"key": self.key}
        for name in RECORDS:
            value = getattr(self, name)
            if self.device is not None:
                import cupy as cp
                value = cp.asnumpy(self.device[name])
            out[name] = np.ascontiguousarray(value)
        return out

    def install(self, records: dict, *, window: bool = False) -> None:
        """Take a checkpoint's records, matched face by face on ``key``.  A
        split run's window takes its own faces out of the domain's."""
        key = np.asarray(records["key"], np.int64)
        if window:
            at = np.searchsorted(key, self.key)
            at = np.minimum(at, max(key.size - 1, 0))
            if key.size == 0 or not np.array_equal(key[at], self.key):
                raise RuntimeError(
                    "the checkpoint's obstacle facets lack faces of this "
                    "window: the buildings, the solid fraction or the grid "
                    "differ from the run that wrote it")
            records = {"key": self.key,
                       **{n: np.asarray(records[n])[at] for n in RECORDS}}
            key = self.key
        if not np.array_equal(key, self.key):
            raise RuntimeError(
                "the checkpoint's obstacle facets are not this domain's "
                f"({key.size} records against {self.key.size} facets, or "
                "other faces): the buildings, the solid fraction or the "
                "grid differ from the run that wrote it")
        for name in RECORDS:
            value = np.asarray(records[name])
            if value.shape != getattr(self, name).shape or value.dtype != np.float32:
                raise RuntimeError(
                    f"the checkpoint's obstacle facet record {name!r} is "
                    f"{value.dtype}{value.shape}, expected "
                    f"float32{getattr(self, name).shape}")
            setattr(self, name, value.copy())
            if self.device is not None:
                import cupy as cp
                self.device[name] = cp.asarray(value)

    def upload(self) -> "Facets":
        import cupy as cp
        f32 = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))
        n = self.count
        self.sun_period = None      # q_sw starts at zero again below
        self.device = dict(
            slot_face=cp.asarray(np.ascontiguousarray(self.slot_face, np.int32)),
            t_hi=f32(self.t_hi), t_lo=f32(self.t_lo),
            thickness=f32(self.thickness), conductivity=f32(self.conductivity),
            heat_capacity=f32(self.heat_capacity), emissivity=f32(self.emissivity),
            h_in=f32(self.h_in), q_sw=cp.zeros(n, cp.float32),
            lw_in=cp.zeros(n, cp.float32), lw_view=cp.ones(n, cp.float32),
            hflux=cp.zeros(n, cp.float32),
            q_surf=cp.zeros(n, cp.float32), q_inside=cp.zeros(n, cp.float32),
            work_c=cp.zeros((n, NODES), cp.float32),
            work_d=cp.zeros((n, NODES), cp.float32))
        if self.origin is not None:
            _upload_geometry(self)
        if self.f_sky is not None:
            self.device["f_sky"] = cp.asarray(self.f_sky)
            self.device["f_ground"] = cp.asarray(self.f_ground)
            self.device["lw_view"] = cp.asarray(self.f_sky + self.f_ground)
        return self


def build(cells, cfg, shape, window=None) -> Facets:
    """The facets of a heat-cell list (:func:`woof.core.obstacles.build_heat_cells`).

    Every surface the list holds becomes a facet.  Its nodes start at the
    cell list's surface temperature (``obstacle_wall_temperature`` on
    facades, ``obstacle_roof_temperature`` on roofs).  ``shape`` is the
    array's ``(nz, ny, nx)``.  The keys are the domain's mass-cell indices:
    a split run's ``window`` (:class:`woof.core.obstacles.ObstacleWindow`)
    turns its array's cells into the domain's, and ``owned`` marks the
    facets of its interior.
    """
    present = cells.ts > 0
    nslot = int(present.shape[1])      # 5 on the WRF route, maxEdges + 1 on hex
    n_cell, n_slot = np.nonzero(present)
    flat = cells.cell.astype(np.int64)[n_cell]
    owned = np.ones(flat.size, bool)
    if window is not None:
        _, ny, nx = shape
        k, rem = np.divmod(flat, ny * nx)
        j, i = np.divmod(rem, nx)
        gi = (window.ci0 + i) % window.nx
        gj = (window.cj0 + j) % window.ny
        flat = (k * window.ny + gj) * window.nx + gi
        owned = ((gi >= window.i0) & (gi < window.i1)
                 & (gj >= window.j0) & (gj < window.j1))
    key = flat * nslot + n_slot
    order = np.argsort(key, kind="stable")
    key, n_cell, n_slot, owned = key[order], n_cell[order], n_slot[order], owned[order]
    slot_face = np.full((int(cells.cell.size), nslot), -1, np.int32)
    slot_face[n_cell, n_slot] = np.arange(key.size, dtype=np.int32)
    roof = n_slot == nslot - 1
    wall_m = material(getattr(cfg, "obstacle_wall_material", ""))
    roof_m = material(getattr(cfg, "obstacle_roof_material", ""))
    prop = lambda name: np.where(roof, getattr(roof_m, name),
                                 getattr(wall_m, name)).astype(np.float32)
    start = cells.ts[n_cell, n_slot].astype(np.float32)
    t_hi = np.repeat(start[:, None], NODES, axis=1)
    h_in = np.where(roof, INDOOR_COEFFICIENT["roof"],
                    INDOOR_COEFFICIENT["wall"]).astype(np.float32)
    receipt = dict(
        facets=int(key.size), facade_facets=int((~roof).sum()),
        roof_facets=int(roof.sum()), layers=LAYERS,
        wall_material=getattr(cfg, "obstacle_wall_material", "") or DEFAULT_MATERIAL,
        roof_material=getattr(cfg, "obstacle_roof_material", "") or DEFAULT_MATERIAL,
        indoor_temperature_k=float(cfg.obstacle_indoor_temperature))
    return Facets(key=key, slot=n_slot.astype(np.int32), slot_face=slot_face,
                  t_hi=t_hi, t_lo=np.zeros_like(t_hi),
                  thickness=prop("thickness"), conductivity=prop("conductivity"),
                  heat_capacity=prop("heat_capacity"), albedo=prop("albedo"),
                  emissivity=prop("emissivity"), h_in=h_in,
                  indoor_temperature=float(cfg.obstacle_indoor_temperature),
                  receipt=receipt, owned=owned)


def attach_geometry(facets: Facets, cells, cfg, z_w, solid, *,
                    periodic_x: bool, periodic_y: bool, window=None,
                    domain=None) -> None:
    """Each facet's centre and column, the solid mask and level heights on
    the device, and the view factors of the sky and the ground.

    A split run's window (``window``, :class:`woof.core.obstacles.
    ObstacleWindow`) marches its rays over the whole domain: ``domain`` is
    the domain's ``(level heights, solid mask, periodic_x, periodic_y)`` and
    each centre is placed in the domain's frame, so every facet's rays are
    the resident run's."""
    import cupy as cp
    nzp1, ny, nx = z_w.shape
    nz = nzp1 - 1
    n_cell, n_slot = np.nonzero(facets.slot_face >= 0)
    face = facets.slot_face[n_cell, n_slot]
    flat = cells.cell.astype(np.int64)[n_cell]
    k, rem = np.divmod(flat, ny * nx)
    j, i = np.divmod(rem, nx)
    dx, dy = float(cfg.dx), float(cfg.dy)
    eps = 1e-3 * min(dx, dy)
    z = 0.5 * (z_w[k, j, i] + z_w[k + 1, j, i])
    z = np.where(n_slot == 4, z_w[k, j, i] + eps, z)
    gi, gj = i, j
    if window is not None:
        gi = (window.ci0 + i) % window.nx
        gj = (window.cj0 + j) % window.ny
        z_w, solid, periodic_x, periodic_y = domain
        nzp1, ny_d, nx_d = z_w.shape
    else:
        ny_d, nx_d = ny, nx
    x = (gi + 0.5) * dx
    y = (gj + 0.5) * dy
    x = np.where(n_slot == 0, gi * dx + eps, np.where(n_slot == 1, (gi + 1) * dx - eps, x))
    y = np.where(n_slot == 2, gj * dy + eps, np.where(n_slot == 3, (gj + 1) * dy - eps, y))
    origin = np.zeros((facets.count, 3))
    origin[face] = np.stack([x, y, z], axis=-1)
    column = np.zeros(facets.count, np.int64)
    column[face] = j * nx + i
    facets.origin = origin.astype(np.float32)
    facets.column = column.astype(np.int32)
    solid = np.asarray(solid) > 0
    tops = np.where(solid, z_w[1:], 0.0)
    ztop = float(tops.max()) + 1e-3 if solid.any() else 0.0
    dz_min = float(np.diff(z_w, axis=0).min())
    ds = 0.25 * min(dx, dy, dz_min)
    span = max(nx_d * dx, ny_d * dy, ztop)
    facets.rays = dict(
        nx=nx_d, ny=ny_d, nz=nz, dx=dx, dy=dy, ds=ds, ztop=ztop,
        max_steps=int(min(np.ceil(4.0 * span / ds), 200000)),
        periodic_x=bool(periodic_x), periodic_y=bool(periodic_y),
        solid=cp.asarray(np.ascontiguousarray(solid, np.uint8)),
        zw=cp.asarray(np.ascontiguousarray(z_w, np.float32)))
    if facets.device is not None:
        _upload_geometry(facets)
    code = cast(facets, sky_directions())
    facets.f_sky = (code == 0).mean(axis=1).astype(np.float32)
    facets.f_ground = (code == 1).mean(axis=1).astype(np.float32)
    facets.receipt.update(
        mean_sky_view=float(facets.f_sky.mean()) if facets.count else 0.0,
        view_rays=int(code.shape[1]))
    if facets.device is not None:
        facets.device["f_sky"] = cp.asarray(facets.f_sky)
        facets.device["f_ground"] = cp.asarray(facets.f_ground)
        facets.device["lw_view"] = cp.asarray(facets.f_sky + facets.f_ground)


def _upload_geometry(facets: Facets) -> None:
    import cupy as cp
    d = facets.device
    d["origin"] = cp.asarray(facets.origin)
    d["column"] = cp.asarray(facets.column)
    d["slot"] = cp.asarray(facets.slot.astype(np.int32))
    d["albedo"] = cp.asarray(np.ascontiguousarray(facets.albedo, np.float32))


def _ray_args(facets: Facets):
    r = facets.rays
    return (np.int32(r["nx"]), np.int32(r["ny"]), np.int32(r["nz"]),
            np.float32(r["dx"]), np.float32(r["dy"]), np.float32(r["ds"]),
            np.float32(r["ztop"]), np.int32(r["max_steps"]),
            np.int32(r["periodic_x"]), np.int32(r["periodic_y"]))


def cast(facets: Facets, dirs) -> np.ndarray:
    """``(n, ndir)`` uint8: what each facet's rays reach, 0 sky, 1 ground,
    2 an obstacle, along ``dirs`` ``(5, ndir, 3)`` (per slot, grid frame)."""
    import cupy as cp
    n = facets.count
    dirs = np.ascontiguousarray(dirs, np.float32)
    ndir = dirs.shape[1]
    code = cp.zeros((n, ndir), cp.uint8)
    if n:
        d = facets.device
        total = n * ndir
        _module().get_function("obstacle_facet_rays")(
            ((total + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
                np.int32(n), np.int32(ndir), *_ray_args(facets), d["origin"],
                d["slot"], cp.asarray(dirs), facets.rays["solid"],
                facets.rays["zw"], code))
    return cp.asnumpy(code)


def sun_vector(declination, hour_angle, latitude_deg, coszen, sina=0.0,
               cosa=1.0) -> np.ndarray:
    """The unit vector towards the sun in the grid frame (x, y, up) from
    WRF's declination and hour angle (radians, the hour angle positive in
    the afternoon), the latitude and COSZEN, turned by the map rotation
    (x = E cosa + N sina, y = N cosa - E sina, WRF's earth-to-grid)."""
    lat = np.deg2rad(float(latitude_deg))
    east = -np.cos(declination) * np.sin(hour_angle)
    north = (np.cos(lat) * np.sin(declination)
             - np.sin(lat) * np.cos(declination) * np.cos(hour_angle))
    v = np.array([east * cosa + north * sina, north * cosa - east * sina,
                  float(coszen)])
    return v / np.linalg.norm(v)


def sun_vectors(declination, hour_angle, latitude_deg, coszen, sina,
                cosa) -> np.ndarray:
    """:func:`sun_vector` per column: ``(ncolumn, 3)``, each column's own
    hour angle, latitude, COSZEN and map rotation (float64)."""
    lat = np.deg2rad(np.asarray(latitude_deg, np.float64))
    h = np.asarray(hour_angle, np.float64)
    east = -np.cos(declination) * np.sin(h)
    north = (np.cos(lat) * np.sin(declination)
             - np.sin(lat) * np.cos(declination) * np.cos(h))
    sina = np.asarray(sina, np.float64)
    cosa = np.asarray(cosa, np.float64)
    v = np.stack([east * cosa + north * sina, north * cosa - east * sina,
                  np.asarray(coszen, np.float64)], axis=-1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def update_sun(state, cfg, facets: Facets) -> None:
    """The facets' absorbed shortwave, once per radiation period (or once
    for a prescribed sun): the beam on each lit facet (a ray towards the sun
    over the obstacle mask), the sky's diffuse times its sky view and the
    ground's reflection times its ground view, all times 1 - albedo."""
    import cupy as cp
    d = facets.device
    if facets.sun_override is not None:
        if facets.sun_period == "override":
            return
        sun = facets.sun_override
        ny, nx = state.p.shape[1:]
        full = lambda v: cp.full(ny * nx, float(v), cp.float32)
        vector = np.asarray(sun["direction"], np.float64)
        vector = np.broadcast_to(vector / np.linalg.norm(vector), (ny * nx, 3))
        dir_h, dif = full(sun["direct_horizontal"]), full(sun["diffuse"])
        alb_g = full(sun.get("ground_albedo", 0.0))
        facets.sun_period = "override"
    else:
        driver = getattr(state, "physics", None)
        geography = getattr(driver, "obstacle_sun_geography", None)
        if (driver is None or geography is None
                or not int(getattr(driver, "ra_sw_physics", 0) or 0)):
            return  # no shortwave: q_sw stays zero
        radt = float(driver.radt_seconds)
        call = getattr(driver, "obstacle_sun_call", None)
        if call is None:
            # A resumed driver before its first radiation call: the call of
            # the regular cadence (an adaptive or offset cadence takes its
            # own from the next call on).
            call = np.floor(float(state.elapsed_seconds) / radt + 1e-6) * radt
        period = float(call)
        if period == facets.sun_period:
            return
        start, lat, lon = geography
        from woof.core.urban_driver import solar_geometry
        solar = solar_geometry(start, period, lat, lon, radt_seconds=radt,
                               generation=getattr(cfg, "solar_generation", "wrf_480"))
        vector = sun_vectors(solar.declin, np.ravel(solar.hrang), lat,
                             np.ravel(solar.coszen),
                             cp.asnumpy(state.sina).ravel(),
                             cp.asnumpy(state.cosa).ravel())
        f = driver.fields
        if "swddir" not in f or "swddif" not in f:
            raise RuntimeError(
                "obstacle_heat_opt = 2 reads the radiation driver's direct "
                "and diffuse surface shortwave (SWDDIR, SWDDIF), which this "
                f"run's shortwave scheme (ra_sw_physics = {driver.ra_sw_physics}) "
                "does not provide")
        dir_h = cp.ascontiguousarray(f["swddir"].ravel())
        dif = cp.ascontiguousarray(f["swddif"].ravel())
        alb_g = cp.ascontiguousarray(f["albedo"].ravel())
        if (float(cp.sum(f["swdown"])) > 0.0
                and float(cp.sum(dir_h) + cp.sum(dif)) == 0.0):
            raise RuntimeError(
                "obstacle_heat_opt = 2: the radiation driver handed over "
                "sunlight (SWDOWN) but no direct/diffuse split (SWDDIR, "
                f"SWDDIF) for ra_sw_physics = {driver.ra_sw_physics}")
        facets.sun_period = period
    n = facets.count
    lit = cp.zeros(n, cp.uint8)
    sun_columns = cp.asarray(np.ascontiguousarray(vector, np.float32))
    _module().get_function("obstacle_facet_sun")(
        ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(n), *_ray_args(facets), sun_columns, d["origin"],
            d["slot"], d["column"], d["albedo"], d["f_sky"], d["f_ground"],
            dir_h, dif, alb_g, facets.rays["solid"], facets.rays["zw"],
            d["q_sw"], lit))
    facets.lit = lit


def update_longwave(state, facets: Facets) -> bool:
    """Each facet's incoming longwave (W m-2) from the sky and the ground
    through its view factors:
    ``F_sky GLW + F_ground (eps_g sigma T_g^4 + (1 - eps_g) GLW)``, with the
    radiation driver's GLW, the land surface's TSK and EMISS at the
    facet's column (every step: the ground's temperature moves).  False
    (longwave off) without a longwave scheme or prescribed longwave."""
    import cupy as cp
    d = facets.device
    col = d["column"]
    if facets.lw_override is not None:
        lw = facets.lw_override
        glw = cp.float32(lw["sky"])
        tg = cp.float32(lw["ground_temperature"])
        eg = cp.float32(lw.get("ground_emissivity", 1.0))
    else:
        driver = getattr(state, "physics", None)
        if driver is None or not int(getattr(driver, "ra_lw_physics", 0) or 0):
            return False
        f = driver.fields
        missing = [n for n in ("glw", "tsk", "emiss") if n not in f]
        if missing:
            raise RuntimeError(
                "obstacle_heat_opt = 2 reads the ground's longwave from "
                f"GLW, TSK and EMISS; this run has no {', '.join(missing)}")
        glw = f["glw"].ravel()[col]
        tg = f["tsk"].ravel()[col]
        eg = f["emiss"].ravel()[col]
    sigma = cp.float32(SIGMA)
    ground = eg * sigma * tg ** 4 + (cp.float32(1.0) - eg) * glw
    d["lw_in"][...] = d["f_sky"] * glw + d["f_ground"] * ground
    return True


def attach(state, cfg, cells, *, z_w=None, solid=None, periodic=(True, True),
           window=None, domain=None) -> Facets | None:
    """Build ``state._obstacle_facets`` from the heat cells; a resumed
    domain installs the records its checkpoint carried."""
    if cells is None or not cells.count:
        restored = getattr(state, "_obstacle_facets_restored", None)
        if (window is None and restored is not None
                and np.asarray(restored["key"]).size):
            raise RuntimeError(
                "the checkpoint carries obstacle facets, but this domain has "
                "none: the buildings, the solid fraction or the grid differ "
                "from the run that wrote it")
        state._obstacle_facets = None
        return None
    facets = build(cells, cfg, state.p.shape, window)
    facets.window = window
    restored = getattr(state, "_obstacle_facets_restored", None)
    if restored is not None:
        facets.install(restored, window=window is not None)
        if window is None:
            state._obstacle_facets_restored = None
    state._obstacle_facets = facets.upload()
    if z_w is not None:
        attach_geometry(facets, cells, cfg, z_w, solid,
                        periodic_x=periodic[0], periodic_y=periodic[1],
                        window=window, domain=domain)
    return facets


# ---- split grids (multi-card and streamed) --------------------------------

def domain_heights(geography, state, spec) -> np.ndarray:
    """The domain's ``(nz + 1, ny, nx)`` base-state level heights above
    ground (m, float64), for a split run's windows (their rays cross the
    whole domain): ``setup/phb`` and ``setup/ht`` of the domain's gatherable
    geography, the window's own 1-D ``phb`` where the geography carries none
    (terrain_opt = 0, where every column has it)."""
    import cupy as cp
    from woof.core import constants as c
    if geography is None:
        raise RuntimeError(
            "obstacle_heat_opt = 2 on a split grid needs the domain geography "
            "(configure_window(..., geography=)) for the facets' rays")
    arrays = getattr(geography, "arrays", geography)
    host = lambda a: np.asarray(a.get() if hasattr(a, "get") else a, np.float64)
    ht = host(arrays["setup/ht"])
    ny, nx = int(spec.ny), int(spec.nx)
    ht = ht.reshape(ny, nx)
    if "setup/phb" in arrays:
        phb = host(arrays["setup/phb"]).reshape(-1, ny, nx)
    else:
        phb = np.asarray(cp.asnumpy(state.phb), np.float64)
        if phb.ndim != 1:
            raise RuntimeError("obstacle_heat_opt = 2: the domain geography "
                               "carries no setup/phb for a 3-D base state")
        phb = np.broadcast_to(phb[:, None, None], (phb.size, ny, nx))
    return phb / c.G - ht[None]


def _window_facets(tiles):
    """Every Facets a split run's tile states hold (current and kept
    windows)."""
    seen = []
    for tile in tiles:
        candidates = [getattr(tile, "_obstacle_facets", None)]
        from woof.core.obstacles import _ATTACHED
        index = _ATTACHED.index("_obstacle_facets")
        for held in (getattr(tile, "_obstacle_windows", None) or {}).values():
            candidates.append(held[index])
        for facets in candidates:
            if facets and all(facets is not s for s in seen):
                seen.append(facets)
    return seen


def domain_count(cfg, heights) -> int:
    """The domain's facet count (the checkpoint records' length), from the
    buildings product and the domain's level heights."""
    from pathlib import Path

    from woof.core.obstacles import _boundary_ring, build_heat_cells
    from woof.static.buildings import read_product
    morph = read_product(Path(cfg.obstacle_file))
    periodic_x = not (cfg.open_x or cfg.specified or cfg.nested)
    periodic_y = not (cfg.open_y or cfg.specified or cfg.nested)
    cells = build_heat_cells(morph, heights, cfg, periodic_x=periodic_x,
                             periodic_y=periodic_y, ring=_boundary_ring(cfg))
    return int((cells.ts > 0).sum())


def split_slots(tiles, cfg) -> dict:
    """``{member: (shape, dtype)}`` of the facet records a split run
    restores (its restart-only members)."""
    if int(getattr(cfg, "obstacle_heat_opt", 0) or 0) != 2:
        return {}
    heights = next((getattr(t, "_obstacle_domain_heights", None) for t in tiles
                    if getattr(t, "_obstacle_domain_heights", None) is not None), None)
    if heights is None:
        return {}
    n = domain_count(cfg, heights)
    return {NAMESPACE + "key": ((n,), np.dtype(np.int64)),
            **{NAMESPACE + name: ((n, NODES), np.dtype(np.float32))
               for name in RECORDS}}


def split_members(tiles, cfg) -> dict:
    """The domain's facet records gathered from a split run's windows: each
    window's owned facets (a halo facet steps beside its owner and is never
    written), sorted by key -- the resident run's records."""
    if int(getattr(cfg, "obstacle_heat_opt", 0) or 0) != 2:
        return {}
    parts = []
    for facets in _window_facets(tiles):
        records = facets.records()
        owned = facets.owned
        parts.append({name: value[owned] for name, value in records.items()})
    if not parts:
        return {}
    records = gather(parts)
    return {NAMESPACE + name: value for name, value in records.items()}


def split_install(tiles, stored) -> None:
    """Give every window of a split run its faces of a checkpoint's
    records: the windows attached now and every window still to attach."""
    keys = [k for k in stored if k.startswith(NAMESPACE)]
    if not keys:
        return
    records = {k[len(NAMESPACE):]: np.asarray(stored[k]) for k in keys}
    for tile in tiles:
        tile._obstacle_facets_restored = records
    for facets in _window_facets(tiles):
        facets.install(records, window=True)


def split_header(members) -> dict | None:
    """The checkpoint header's facet entry for gathered records."""
    key = members.get(NAMESPACE + "key")
    if key is None:
        return None
    return {"schema": 1, "nodes": NODES, "slots": SLOTS,
            "records": list(RECORDS), "count": int(np.asarray(key).size)}


@cuda_cache(maxsize=None)
def _module():
    from woof.core.kernels import load_module_no_ftz
    return load_module_no_ftz("obstacle_facets", no_fmad=True)


def apply(state, cfg, cells, *, final: bool) -> None:
    """The facets' sensible heat into this RK stage's ``rth_t``; after the
    last stage (``final``), one conduction step of every facet's slab."""
    facets = state._obstacle_facets
    if facets is None:
        return
    nz, ny, nx = state.p.shape
    cell, _, dzc = cells.device
    d = facets.device
    thb = state.thb
    theta_m = bool(getattr(state, "use_theta_m", 0)) and state.qv is not None
    qv = state.qv if theta_m else state.thp
    mod = _module()
    mod.get_function("obstacle_facet_heat")(
        ((cells.count + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(cells.count), np.int32(nx), np.int32(ny),
            np.int32(NODES), np.int32(thb.ndim == 3), np.int32(theta_m),
            np.float32(cfg.dx), np.float32(cfg.dy), np.float32(cfg.dt),
            np.float32(cfg.obstacle_wall_z0), cell, d["slot_face"], dzc,
            d["t_hi"], d["t_lo"], thb, state.thp, qv, state.p, state.alt,
            state.u, state.v, state.w, state.dnw, state.msft,
            np.int32(bool(state.has_msf)), state.rth_t, d["hflux"]))
    if final:
        lw_on = False
        if facets.rays is not None:
            update_sun(state, cfg, facets)
            lw_on = update_longwave(state, facets)
        step(facets, cfg.dt, lw_on=lw_on)


def step(facets: Facets, dt: float, *, lw_on: bool) -> None:
    """One backward-Euler conduction step of every facet (device)."""
    d = facets.device
    n = facets.count
    _module().get_function("obstacle_facet_step")(
        ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(n), np.int32(NODES), np.float32(dt),
            np.float32(facets.indoor_temperature), d["thickness"],
            d["conductivity"], d["heat_capacity"], d["emissivity"], d["h_in"],
            d["q_sw"], d["lw_in"], d["lw_view"], np.int32(bool(lw_on)),
            d["hflux"],
            d["t_hi"], d["t_lo"], d["work_c"], d["work_d"], d["q_surf"],
            d["q_inside"]))


def slab_probe(*, nodes: int, steps: int, dt: float, t_start, thickness,
               conductivity, heat_capacity, q_sw, h_in=0.0, t_in=0.0,
               hflux=0.0, emissivity=0.9, lw_in=0.0, lw_view=1.0,
               lw_on=False):
    """The step kernel alone on standalone slabs (the conduction checks):
    ``steps`` steps of ``nodes`` nodes from ``t_start``; returns the
    temperatures (float64 of the pair), ``q_surf`` and ``q_inside`` of the
    last step and the storage change of that step (float64, J m-2)."""
    import cupy as cp
    q_sw = np.atleast_1d(np.asarray(q_sw, np.float32))
    n = q_sw.size
    full = lambda v: cp.asarray(np.broadcast_to(np.asarray(v, np.float32), (n,)).copy())
    t0 = np.broadcast_to(np.asarray(t_start, np.float32), (n, nodes)).copy()
    hi, lo = cp.asarray(t0), cp.zeros((n, nodes), cp.float32)
    work_c, work_d = cp.zeros_like(hi), cp.zeros_like(hi)
    q_surf, q_inside = cp.zeros(n, cp.float32), cp.zeros(n, cp.float32)
    args = [full(thickness), full(conductivity), full(heat_capacity),
            full(emissivity), full(h_in), cp.asarray(q_sw), full(lw_in),
            full(lw_view), np.int32(bool(lw_on)), full(hflux)]
    fn = _module().get_function("obstacle_facet_step")
    before = None
    for i in range(int(steps)):
        if i == int(steps) - 1:
            before = cp.asnumpy(hi).astype(np.float64) + cp.asnumpy(lo)
        fn(((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(n), np.int32(nodes), np.float32(dt), np.float32(t_in),
            *args, hi, lo, work_c, work_d, q_surf, q_inside))
    after = cp.asnumpy(hi).astype(np.float64) + cp.asnumpy(lo)
    h = np.asarray(thickness, np.float64) / (nodes - 1)
    weight = np.ones(nodes)
    weight[0] = weight[-1] = 0.5
    storage = (np.asarray(heat_capacity, np.float64) * h)[..., None] \
        * weight * (after - before)
    return dict(temperature=after, q_surf=cp.asnumpy(q_surf).astype(np.float64),
                q_inside=cp.asnumpy(q_inside).astype(np.float64),
                storage=storage.sum(axis=-1))


# ---- checkpoint records ----------------------------------------------------

def manifest(state) -> dict:
    facets = getattr(state, "_obstacle_facets", None)
    if not facets:
        return {}
    return {NAMESPACE + name: value for name, value in facets.records().items()}


def header(state) -> dict | None:
    facets = getattr(state, "_obstacle_facets", None)
    if not facets:
        return None
    return {"schema": 1, "nodes": NODES, "slots": SLOTS,
            "records": list(RECORDS), "count": facets.count}


def validate(head, stored, cfg) -> None:
    """Refuse a checkpoint whose facet records this run cannot take (raises
    ValueError naming what is wrong)."""
    keys = {k for k in stored if k.startswith(NAMESPACE)}
    if head is None and not keys:
        return
    if int(getattr(cfg, "obstacle_heat_opt", 0) or 0) != 2:
        raise ValueError("the checkpoint carries obstacle facets, but this "
                         "run does not set obstacle_heat_opt = 2")
    if (not isinstance(head, dict) or head.get("schema") != 1
            or head.get("nodes") != NODES or head.get("slots") != SLOTS
            or head.get("records") != list(RECORDS)
            or keys != {NAMESPACE + n for n in ("key", *RECORDS)}):
        raise ValueError(f"malformed obstacle facet records ({head!r}, "
                         f"{sorted(keys)})")
    key = np.asarray(stored[NAMESPACE + "key"])
    count = head.get("count")
    if (key.dtype != np.int64 or key.shape != (count,)
            or (key.size > 1 and not np.all(np.diff(key) > 0))):
        raise ValueError("obstacle facet keys are not one sorted int64 "
                         f"record per face ({key.dtype}{key.shape})")
    for name in RECORDS:
        value = np.asarray(stored[NAMESPACE + name])
        if value.dtype != np.float32 or value.shape != (count, NODES):
            raise ValueError(f"obstacle facet record {name!r} is "
                             f"{value.dtype}{value.shape}")


def stash(stored, state) -> None:
    """Hold a checkpoint's facet records for the domain's attach (or
    install them now when the domain is already attached)."""
    keys = [k for k in stored if k.startswith(NAMESPACE)]
    if not keys:
        return
    records = {k[len(NAMESPACE):]: np.asarray(stored[k]) for k in keys}
    facets = getattr(state, "_obstacle_facets", None)
    if facets:
        facets.install(records)
    else:
        state._obstacle_facets_restored = records


def gather(parts) -> dict:
    """Records from several ranks' windows as one domain's: concatenated and
    sorted by key.  A face held twice (a halo) must carry equal words."""
    parts = [p for p in parts if p["key"].size]
    if not parts:
        return {"key": np.zeros(0, np.int64),
                **{n: np.zeros((0, NODES), np.float32) for n in RECORDS}}
    key = np.concatenate([p["key"] for p in parts])
    order = np.argsort(key, kind="stable")
    key = key[order]
    out = {"key": key}
    for name in RECORDS:
        out[name] = np.concatenate([p[name] for p in parts])[order]
    dup = np.flatnonzero(np.diff(key) == 0)
    for name in RECORDS:
        if not np.array_equal(out[name][dup].view(np.uint32),
                              out[name][dup + 1].view(np.uint32)):
            raise ValueError(f"a face held by two ranks differs in {name!r}")
    keep = np.ones(key.size, bool)
    keep[dup + 1] = False
    return {name: value[keep] for name, value in out.items()}


__all__ = ["SIGMA", "update_longwave", "NORMALS", "SKY_AZIMUTHS", "SKY_RINGS", "attach_geometry", "cast",
           "sky_directions", "sun_vector", "update_sun", "DEFAULT_MATERIAL", "Facets", "HEADER_KEY", "INDOOR_COEFFICIENT",
           "LAYERS", "MATERIALS", "Material", "NAMESPACE", "NODES", "RECORDS",
           "apply", "attach", "build", "gather", "header", "manifest",
           "slab_probe", "stash", "step", "validate"]
