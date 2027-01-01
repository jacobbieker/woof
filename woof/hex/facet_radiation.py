"""Shortwave and longwave on the hex mesh's facets (``--obstacle-heat-opt 2``).

The WRF route's facets (:mod:`woof.core.obstacle_facets`) absorb the
radiation driver's direct and diffuse shortwave, with obstacle shadows and
sky and ground view factors from rays marched over the solid mask, and
exchange longwave with the sky and the ground through the same view
factors.  This module does the same over a Voronoi mesh's cells:

* every facet gets a centre and a frame in the mesh's Cartesian frame
  (metres relative to a reference point on the sphere, so float32 keeps
  millimetres): a facade at its edge's midpoint, mid-layer, facing from the
  solid cell to the fluid one; a roof at its cell's centre, facing up;
* a ray's column is the cell whose centre is nearest, found by walking
  neighbours; its height is above the sphere (flat ground);
* view factors come once, at attach, from the same 512 cosine-weighted rays
  as the WRF route's; the sun is WRF's solar geometry at each column.

On the WOOF-physics route the radiation comes from the physics seam's
``PhysicsDriver`` (a ``phase2_observers`` hook hands it over every step):
SWDDIR/SWDDIF (the facets ask the driver for the Ruiz-Arias split),
ALBEDO, GLW, TSK and EMISS per column.  Idealised runs prescribe them
(``Facets.sun_override``, ``Facets.lw_override``).  The shortwave is
recomputed at each radiation call and otherwise held; checkpoints carry it
(``q_sw``) with the facets' temperatures, so a resume holds the same value
until the next call.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from woof.core import obstacle_facets as of

_BLOCK = 128


@dataclass
class MeshRays:
    """Device arrays the mesh ray kernels read, and their scalars."""

    centre: object          # (nCells, 3) float32, metres from the reference point
    up_cell: object         # (nCells, 3) float32, each cell's local vertical
    east: np.ndarray        # (nCells, 3) float64 host, each cell's local east
    north: np.ndarray       # (nCells, 3) float64 host
    cells_on_cell: object
    n_edges_on_cell: object
    boundary: object
    solid: object
    zw: object
    ncells: int
    nlev: int
    max_edges: int
    ds: float
    ztop: float
    max_steps: int
    up: tuple               # the reference point's vertical (unit)
    radius: float
    origin: object = None   # (n, 3) device, per facet
    frame: object = None    # (n, 6) device: normal, first tangent
    column: object = None   # (n,) device int32

    def args(self):
        return (np.int32(self.ncells), np.int32(self.nlev), np.int32(self.max_edges),
                np.float32(self.ds), np.float32(self.ztop), np.int32(self.max_steps),
                np.float32(self.up[0]), np.float32(self.up[1]), np.float32(self.up[2]),
                np.float32(self.radius))

    def tables(self):
        return (self.centre, self.cells_on_cell, self.n_edges_on_cell,
                self.boundary, self.solid, self.zw)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def attach(cp, facets, heat_cells, mesh, host_mesh, solid, *, n_real=None) -> MeshRays:
    """Build the facets' ray geometry and view factors (``facets.f_sky``,
    ``facets.f_ground``, device ``lw_view``).  ``mesh`` is the host
    :class:`woof.hex.mesh` (zero-based connectivity, binary64 centres);
    ``solid`` the ``(nlev, nCells)`` solid layers; ``n_real`` the cells of
    the product (a limited-area run's padded column after them is a
    boundary)."""
    a = mesh.arrays
    xyz = np.stack([np.asarray(a[n], np.float64) for n in ("xCell", "yCell", "zCell")], axis=-1)
    coc = np.asarray(a["cellsOnCell"], np.int64)
    neoc = np.asarray(a["nEdgesOnCell"], np.int64)
    n_mesh = xyz.shape[0]
    # The resident arrays (heat cells, z_w, solid) carry a limited-area
    # run's padded column after the mesh's cells: pad the centres and the
    # neighbour tables to the same width (the pad column is a boundary).
    nc = int(np.asarray(host_mesh.z_w).shape[1])
    if nc > n_mesh:
        pad = nc - n_mesh
        xyz = np.concatenate([xyz, np.repeat(xyz[-1:], pad, axis=0)])
        coc = np.concatenate([coc, np.full((pad, coc.shape[1]), -1, np.int64)])
        neoc = np.concatenate([neoc, np.zeros(pad, np.int64)])
    radius = float(np.linalg.norm(xyz[:n_mesh], axis=1).mean())
    unit = _unit(xyz)
    max_edges = coc.shape[1]
    used = np.arange(max_edges)[None, :] < neoc[:, None]
    n_real = n_mesh if n_real is None else min(int(n_real), n_mesh)
    boundary = (used & ((coc < 0) | (coc >= n_real))).any(axis=1)
    boundary |= np.arange(nc) >= n_real
    z_w = np.asarray(host_mesh.z_w, np.float64)
    nlev = z_w.shape[0] - 1
    flat = heat_cells.cell.astype(np.int64)
    n_cell, n_slot = np.nonzero(facets.slot_face >= 0)
    face = facets.slot_face[n_cell, n_slot]
    k, c = np.divmod(flat[n_cell], nc)
    ref_cell = int(c[0]) if c.size else 0
    up0 = unit[ref_cell]
    x0 = radius * up0
    pole = np.array([0.0, 0.0, 1.0])
    east = np.cross(pole, unit)
    flat_east = np.linalg.norm(east, axis=1) < 1e-9
    east[flat_east] = np.array([1.0, 0.0, 0.0])
    east = _unit(east)
    north = np.cross(unit, east)
    eps = 1e-3 * float(np.min(np.asarray(host_mesh.dc_edge)))
    roof = n_slot == heat_cells.ts.shape[1] - 1
    eoc = np.asarray(host_mesh.edges_on_cell, np.int64)
    coe = np.asarray(host_mesh.cells_on_edge, np.int64)
    origin = np.zeros((facets.count, 3))
    frame = np.zeros((facets.count, 6))
    # Facades: the edge between the fluid cell c and its solid neighbour o.
    w = ~roof
    e = eoc[c[w], n_slot[w]]
    o = np.where(coe[e, 0] == c[w], coe[e, 1], coe[e, 0])
    mid = _unit(unit[c[w]] + unit[o])
    normal = unit[c[w]] - unit[o]
    normal = _unit(normal - (normal * mid).sum(axis=1, keepdims=True) * mid)
    zmid = 0.5 * (z_w[k[w], c[w]] + z_w[k[w] + 1, c[w]])
    origin[face[w]] = mid * (radius + zmid)[:, None] + eps * normal - x0
    frame[face[w]] = np.concatenate([normal, mid], axis=1)
    # Roofs: the fluid cell's centre, on the solid layer below.
    r = roof
    origin[face[r]] = unit[c[r]] * (radius + z_w[k[r], c[r]] + eps)[:, None] - x0
    frame[face[r]] = np.concatenate([unit[c[r]], east[c[r]]], axis=1)
    column = np.zeros(facets.count, np.int32)
    column[face] = c
    solid = np.asarray(solid) > 0
    tops = np.where(solid, z_w[1:], 0.0)
    ztop = float(tops.max()) + 1e-3 if solid.any() else 0.0
    ds = 0.25 * min(float(np.min(np.asarray(host_mesh.dc_edge))),
                    float(np.diff(z_w, axis=0).min()))
    span = max(ztop, float(np.sqrt(np.asarray(host_mesh.area_cell, np.float64).sum())))
    f32 = lambda v: cp.asarray(np.ascontiguousarray(v, np.float32))
    rays = MeshRays(
        centre=f32(xyz - x0), up_cell=f32(unit), east=east, north=north,
        cells_on_cell=cp.asarray(np.ascontiguousarray(np.where(used, coc, -1), np.int32)),
        n_edges_on_cell=cp.asarray(np.ascontiguousarray(neoc, np.int32)),
        boundary=cp.asarray(np.ascontiguousarray(boundary, np.uint8)),
        solid=cp.asarray(np.ascontiguousarray(solid, np.uint8)),
        zw=f32(z_w), ncells=nc, nlev=nlev, max_edges=max_edges, ds=ds, ztop=ztop,
        max_steps=int(min(np.ceil(4.0 * span / ds), 200000)), up=tuple(up0),
        radius=radius, origin=f32(origin), frame=f32(frame),
        column=cp.asarray(column))
    code = cast(cp, facets, rays)
    facets.f_sky = (code == 0).mean(axis=1).astype(np.float32)
    facets.f_ground = (code == 1).mean(axis=1).astype(np.float32)
    d = facets.device
    d["f_sky"] = cp.asarray(facets.f_sky)
    d["f_ground"] = cp.asarray(facets.f_ground)
    d["lw_view"] = cp.asarray(facets.f_sky + facets.f_ground)
    d["albedo"] = f32(facets.albedo)
    facets.origin = origin.astype(np.float32)
    facets.column = column
    facets.receipt.update(mean_sky_view=float(facets.f_sky.mean()) if facets.count else 0.0,
                          view_rays=int(code.shape[1]))
    return rays


def cast(cp, facets, rays, rings=of.SKY_RINGS, azimuths=of.SKY_AZIMUTHS) -> np.ndarray:
    """``(n, rings * azimuths)`` uint8: what each facet's view-factor rays
    reach (0 sky, 1 ground, 2 an obstacle)."""
    n = facets.count
    ndir = rings * azimuths
    code = cp.zeros((n, ndir), cp.uint8)
    if n:
        phi = (np.arange(azimuths) + 0.5) * 2.0 * np.pi / azimuths
        total = n * ndir
        of._module().get_function("obstacle_facet_rays_mesh")(
            ((total + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
                np.int32(n), np.int32(rings), np.int32(azimuths), *rays.args(),
                rays.origin, rays.frame, rays.column, *rays.tables(),
                cp.asarray(np.cos(phi).astype(np.float32)),
                cp.asarray(np.sin(phi).astype(np.float32)), code))
    return cp.asnumpy(code)


def _sun_columns(driver, rays, call, cfg_generation="wrf_480"):
    """The unit vector towards the sun at every column (mesh frame,
    float64), from WRF's solar geometry at the radiation call ``call``."""
    from woof.core.urban_driver import solar_geometry
    start, lat, lon = driver.obstacle_sun_geography
    radt = float(driver.radt_seconds)
    solar = solar_geometry(start, call, lat, lon, radt_seconds=radt,
                           generation=cfg_generation)
    enu = of.sun_vectors(solar.declin, np.ravel(solar.hrang), lat,
                         np.ravel(solar.coszen), 0.0, 1.0)
    n = min(enu.shape[0], rays.ncells)
    up = np.asarray(rays.up_cell.get() if hasattr(rays.up_cell, "get") else rays.up_cell, np.float64)
    vec = np.zeros((rays.ncells, 3))
    vec[:n] = (enu[:n, :1] * rays.east[:n] + enu[:n, 1:2] * rays.north[:n]
               + enu[:n, 2:3] * up[:n])
    return vec


def update(cp, facets, rays, driver) -> bool:
    """Shortwave (at each radiation call, or once for a prescribed sun) and
    longwave (every step) of the hex facets; returns whether longwave is on."""
    d = facets.device
    nc = rays.ncells
    col = d["column"] if "column" in d else None
    if col is None:
        d["column"] = col = cp.asarray(np.ascontiguousarray(facets.column, np.int32))
    if facets.sun_override is not None:
        if facets.sun_period != "override":
            sun = facets.sun_override
            vec = np.broadcast_to(_unit(np.asarray(sun["direction"], np.float64)), (nc, 3))
            full = lambda v: cp.full(nc, float(v), cp.float32)
            _sun(cp, facets, rays, vec, full(sun["direct_horizontal"]), full(sun["diffuse"]),
                 full(sun.get("ground_albedo", 0.0)))
            facets.sun_period = "override"
    elif (driver is not None and int(getattr(driver, "ra_sw_physics", 0) or 0)
          and getattr(driver, "obstacle_sun_call", None) is not None
          and driver.obstacle_sun_call != facets.sun_period):
        f = driver.fields
        vec = _sun_columns(driver, rays, float(driver.obstacle_sun_call))
        column_field = lambda name: _columns(cp, f[name], nc)
        _sun(cp, facets, rays, vec, column_field("swddir"), column_field("swddif"),
             column_field("albedo"))
        facets.sun_period = driver.obstacle_sun_call
    if facets.lw_override is not None:
        lw = facets.lw_override
        glw = cp.float32(lw["sky"])
        tg = cp.float32(lw["ground_temperature"])
        eg = cp.float32(lw.get("ground_emissivity", 1.0))
    elif driver is not None and int(getattr(driver, "ra_lw_physics", 0) or 0):
        f = driver.fields
        glw = _columns(cp, f["glw"], nc)[col]
        tg = _columns(cp, f["tsk"], nc)[col]
        eg = _columns(cp, f["emiss"], nc)[col]
    else:
        return False
    sigma = cp.float32(of.SIGMA)
    ground = eg * sigma * tg ** 4 + (cp.float32(1.0) - eg) * glw
    d["lw_in"][...] = d["f_sky"] * glw + d["f_ground"] * ground
    return True


def _columns(cp, field, nc):
    """A physics field of the seam's ``(1, ncol)`` grid as ``(nCells,)``."""
    flat = cp.ascontiguousarray(field.reshape(-1))
    if flat.size < nc:
        raise ValueError(f"the physics grid has {flat.size} columns, the mesh {nc} cells")
    return flat[:nc]


def _sun(cp, facets, rays, vec, dir_h, dif, alb_g):
    n = facets.count
    d = facets.device
    lit = cp.zeros(n, cp.uint8)
    of._module().get_function("obstacle_facet_sun_mesh")(
        ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(n), *rays.args(),
            cp.asarray(np.ascontiguousarray(vec, np.float32)), rays.up_cell,
            rays.origin, rays.frame, rays.column, d["albedo"], d["f_sky"], d["f_ground"],
            cp.ascontiguousarray(dir_h), cp.ascontiguousarray(dif),
            cp.ascontiguousarray(alb_g), *rays.tables(), d["q_sw"], lit))
    facets.lit = lit


class SeamObserver:
    """The WOOF-physics seam's driver, handed to the facets every step (a
    ``phase2_observers`` hook), with the solar geography the driver's
    radiation call records its time against."""

    def __init__(self, heat, start_time, lat_deg, lon_deg):
        self.heat = heat
        self.geography = (start_time, np.asarray(lat_deg, np.float32).ravel(),
                          np.asarray(lon_deg, np.float32).ravel())

    def observe(self, seam) -> None:
        driver = seam._driver
        if getattr(driver, "obstacle_sun_geography", None) is None:
            driver.obstacle_sun_geography = self.geography
        self.heat.physics = driver

    def commit(self) -> None:
        pass

    def discard(self) -> None:
        pass


def hook(seam, observer) -> None:
    """Hand ``seam`` the observer (once per seam), and its driver the solar
    geography at once, so the first radiation call records its time."""
    driver = getattr(seam, "_driver", None)
    if driver is not None and getattr(driver, "obstacle_sun_geography", None) is None:
        driver.obstacle_sun_geography = observer.geography
    observers = tuple(getattr(seam, "phase2_observers", ()))
    if observer.observe not in observers:
        seam.phase2_observers = observers + (observer.observe,)


__all__ = ["MeshRays", "SeamObserver", "attach", "cast", "hook", "update"]
