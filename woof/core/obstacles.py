"""Porous immersed obstacles: resolved buildings on the WRF route (opt-in).

``obstacle_opt = 1`` represents buildings and other solid obstacles at LES and
high resolution. It is woof's own option, beyond WRF parity, and never a
default. The geometry is a ``woof-buildings.v1`` morphology
(:mod:`woof.static.buildings`), rasterised once onto the domain's own cells.
The solid volume fraction of each layer comes from the building height
histogram and the heights of the base-state levels above ground
(``phb/g - ht``); the geometry is static, so a restart rebuilds the same
coefficients.

Every momentum face touching an obstacle gets a rate ``k = a/dt + b |U|``:

* ``a = obstacle_relax_factor`` where either mass cell sharing the face is
  solid (solid fraction >= ``obstacle_solid_fraction``). This is a Brinkman
  volume penalisation (Angot, Bruneau and Fabrie 1999) that blocks flow
  through facades and roofs, the C-grid "blocked face" rule;
* ``b = Cd a_f + W``. ``Cd a_f`` is canopy form drag in partly built cells
  (``a_f`` the frontal area density, from the cell's frontal area index
  spread over its building volume profile; Cd = ``obstacle_drag_coefficient``,
  BEP's 0.4). ``W`` is log-law wall stress, ``(kappa/ln(d/z0))^2 / spacing``
  per solid neighbour beside or below an open face, with d half the
  spacing and z0 = ``obstacle_wall_z0``.

The kernel subtracts ``k/(1 + k dt)`` times the coupled momentum from that
face's RK-stage tendency, after the stage's own slow tendencies, every RK
stage. That bounded implicit-rate form is unconditionally stable inside
RK3, and the acoustic steps carry it as part of the held slow forcing, as
they carry advection and the pressure-gradient terms. No acoustic kernel
changes. Without obstacles nothing is built and nothing launches, so the off
path is the code that ran before. Scalars are not masked: advection through
a blocked face vanishes with its velocity, but sub-grid diffusion across it
does not, and buildings exchange no heat or moisture (documented
limitations).  ``obstacle_opt = 2`` is all of the above plus chem rows kept
out of the solid cells (:mod:`woof.core.obstacle_scalars`), and
``obstacle_diffusion_opt = 1`` closes the sub-grid diffusion at the solid
cells' faces (:mod:`woof.core.obstacle_diffusion`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from woof.core.device_cache import cuda_cache

#: Von Karman constant of the wall law.
KARMAN = 0.4
OBSTACLE_OPTIONS = (0, 1, 2)
_BLOCK = 128


@dataclass
class ObstacleFaces:
    """Device face lists and the host receipt of one domain's obstacles."""

    face: object
    a: object
    b: object
    counts: tuple[int, int, int]
    receipt: dict = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts)


#: The wall law needs the face well above the roughness: d >= this x z0.
WALL_MIN_D_OVER_Z0 = 10.0


def _wall_coefficient(spacing, z0):
    """Wall-law drag per metre for a wall ``spacing/2`` from the face."""
    spacing = np.asarray(spacing, np.float64)
    d = 0.5 * spacing
    if np.any(d < WALL_MIN_D_OVER_Z0 * z0):
        raise ValueError(
            f"obstacle_wall_z0 = {z0:g} m is too rough for a {float(np.min(spacing)):g} m "
            f"spacing: the wall law needs half the spacing to be at least "
            f"{WALL_MIN_D_OVER_Z0:g} z0")
    return (KARMAN / np.log(d / z0)) ** 2 / spacing


def _shift(field3, offset, axis, periodic):
    """``field3`` moved by ``offset`` cells along ``axis`` (0 beyond an
    open edge)."""
    if periodic:
        return np.roll(field3, -offset, axis=axis)
    out = np.zeros_like(field3)
    n = field3.shape[axis]
    src = [slice(None)] * field3.ndim
    dst = [slice(None)] * field3.ndim
    if offset > 0:
        src[axis], dst[axis] = slice(offset, n), slice(0, n - offset)
    else:
        src[axis], dst[axis] = slice(0, n + offset), slice(-offset, n)
    out[tuple(dst)] = field3[tuple(src)]
    return out


def layer_heights(state) -> np.ndarray:
    """(nz + 1, ny, nx) base-state w-level heights above ground (m)."""
    from woof.core import constants as c
    import cupy as cp

    nz, ny, nx = state.p.shape
    phb = np.asarray(cp.asnumpy(state.phb), np.float64)
    ht = np.asarray(cp.asnumpy(state.ht), np.float64)
    if phb.ndim == 1:
        phb = np.broadcast_to(phb[:, None, None], (nz + 1, ny, nx))
    return phb / c.G - ht[None]


def _solid_cells(morph, z_w, cfg, ring):
    """``(phi, solid, keep)``: each layer's building fraction, the solid
    mask (float 0/1) and the kept (non-ring) columns, None when no ring."""
    nzp1, ny, nx = z_w.shape
    nz = nzp1 - 1
    if morph.shape != (ny, nx):
        raise ValueError(f"buildings product is {morph.shape}, the domain "
                         f"mass grid is {(ny, nx)}")
    phi = np.zeros((nz, ny, nx))
    for k in range(nz):
        phi[k] = morph.solid_fraction(z_w[k], z_w[k + 1])
    keep = None
    if isinstance(ring, np.ndarray):
        # A split run's window: the domain's ring cropped to the window
        # (:func:`window_keep`).
        keep = ring
        phi *= keep[None]
    else:
        ring_y, ring_x = (ring, ring) if np.isscalar(ring) else ring
        if ring_y > 0 or ring_x > 0:
            keep = np.zeros((ny, nx), bool)
            keep[ring_y:ny - ring_y, ring_x:nx - ring_x] = True
            phi *= keep[None]
    phi = np.clip(phi, 0.0, 1.0)
    solid = (phi >= float(cfg.obstacle_solid_fraction)).astype(np.float64)
    return phi, solid, keep


def build_coefficients(morph, z_w, cfg, *, periodic_x: bool,
                       periodic_y: bool, ring=0):
    """Host face coefficients from a morphology and level heights.

    ``ring`` cells next to the domain edges hold no obstacles: an int for
    both axes or a ``(ring_y, ring_x)`` pair (0 on a periodic axis), or a
    ``(ny, nx)`` bool mask of the kept columns (a split run's window,
    :func:`window_keep`).

    Returns ``(faces_u, faces_v, faces_w, receipt)``; each faces tuple is
    ``(flat_index, a, b)`` over that component's own array, only for faces
    with ``a > 0`` or ``b > 0``.
    """
    nzp1, ny, nx = z_w.shape
    nz = nzp1 - 1
    phi, solid, keep = _solid_cells(morph, z_w, cfg, ring)
    dz = np.diff(z_w, axis=0)
    trimmed = keep is not None
    # Frontal area density of the open (porous) part: the cell's frontal
    # area index spread over its building volume profile.
    volume = (phi * dz).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(volume[None] > 0, phi / volume[None], 0.0)
    open_cell = 1.0 - solid
    fx = np.asarray(morph.frontal_x, np.float64)
    fy = np.asarray(morph.frontal_y, np.float64)
    if trimmed:
        fx = fx * keep
        fy = fy * keep
    cd = float(cfg.obstacle_drag_coefficient)
    ax = cd * fx[None] * share * open_cell
    ay = cd * fy[None] * share * open_cell
    z0 = float(cfg.obstacle_wall_z0)
    relax = float(cfg.obstacle_relax_factor)
    wx = float(_wall_coefficient(cfg.dx, z0))
    wy = float(_wall_coefficient(cfg.dy, z0))
    wz = _wall_coefficient(dz, z0)

    def sx(f, o):
        return _shift(f, o, 2, periodic_x)

    def sy(f, o):
        return _shift(f, o, 1, periodic_y)

    def sz(f, o):
        return _shift(f, o, 0, False)

    # u faces: face i lies between cells i-1 (L) and i (R).
    def u_faces(cellf):
        left = sx(cellf, -1)                     # cell i-1 at index i
        right = cellf
        out = np.empty((nz, ny, nx + 1))
        out[..., :nx] = np.maximum(left, right) if cellf is solid else \
            0.5 * (left + right)
        out[..., nx] = out[..., 0] if periodic_x else 0.0
        if not periodic_x:
            out[..., 0] = 0.0
        return out

    def v_faces(cellf):
        south = sy(cellf, -1)
        north = cellf
        out = np.empty((nz, ny + 1, nx))
        out[:, :ny] = np.maximum(south, north) if cellf is solid else \
            0.5 * (south + north)
        out[:, ny] = out[:, 0] if periodic_y else 0.0
        if not periodic_y:
            out[:, 0] = 0.0
        return out

    # Solid neighbours of each cell (each wall counts once), averaged onto
    # the open faces between cell pairs.
    side_y = sy(solid, 1) + sy(solid, -1)               # per cell, y sides
    side_x = sx(solid, 1) + sx(solid, -1)
    below = sz(solid, -1)                               # cell k-1 at k
    u_a = relax * u_faces(solid)
    u_open = u_a == 0
    u_b = u_faces(ax) + u_open * (wy * u_faces(side_y)
                                  + u_faces(below * wz))
    v_a = relax * v_faces(solid)
    v_open = v_a == 0
    v_b = v_faces(ay) + v_open * (wx * v_faces(side_x)
                                  + v_faces(below * wz))
    # w faces k = 1..nz-1 between cells k-1 and k; no porous drag.
    w_a = np.zeros((nz + 1, ny, nx))
    w_b = np.zeros((nz + 1, ny, nx))
    w_a[1:nz] = relax * np.maximum(solid[:-1], solid[1:])
    lateral = (wx * 0.5 * (side_x[:-1] + side_x[1:])
               + wy * 0.5 * (side_y[:-1] + side_y[1:]))
    w_b[1:nz] = (w_a[1:nz] == 0) * lateral

    def listed(a, b):
        hit = np.flatnonzero((a.ravel() > 0) | (b.ravel() > 0))
        return (hit.astype(np.int32), a.ravel()[hit].astype(np.float32),
                b.ravel()[hit].astype(np.float32))

    faces = (listed(u_a, u_b), listed(v_a, v_b), listed(w_a, w_b))
    receipt = dict(
        solid_cells=int(solid.sum()), porous_cells=int(
            ((phi > 0) & (solid == 0)).sum()),
        building_volume_column_sum_m=float(volume.sum()),
        faces=[int(f[0].size) for f in faces],
        max_layer_fraction=float(phi.max()) if phi.size else 0.0)
    return (*faces, receipt)


def _boundary_ring(cfg) -> tuple[int, int]:
    """``(ring_y, ring_x)``: the edge cells left free of obstacles.

    Specified and nested domains keep the relaxation zone plus one on every
    side; an open axis keeps two cells; a periodic axis keeps none.
    """
    if cfg.specified or cfg.nested:
        ring = int(cfg.spec_bdy_width) + 1
        return ring, ring
    return (2 if cfg.open_y else 0), (2 if cfg.open_x else 0)


@dataclass(frozen=True)
class ObstacleWindow:
    """Where a split run's slab or tile array sits in its domain.

    ``cj0``/``ci0`` is the domain cell at array index 0 (negative or past
    the edge only on a periodic axis, which wraps), ``cny``/``cnx`` the
    array's extents and ``ny``/``nx`` the domain's.
    """

    cj0: int
    ci0: int
    cny: int
    cnx: int
    ny: int
    nx: int
    #: The interior the window owns (domain columns ``i0:i1``, rows
    #: ``j0:j1``; the spec's), for records gathered from windows.
    i0: int = 0
    i1: int = 0
    j0: int = 0
    j1: int = 0

    def rows(self) -> np.ndarray:
        return np.arange(self.cj0, self.cj0 + self.cny) % self.ny

    def columns(self) -> np.ndarray:
        return np.arange(self.ci0, self.ci0 + self.cnx) % self.nx


def window_morphology(morph, window: ObstacleWindow):
    """``morph`` (on the domain's grid) cropped to ``window``."""
    import dataclasses
    jj, ii = window.rows(), window.columns()
    shape = tuple(morph.shape)
    cropped = {}
    for item in dataclasses.fields(morph):
        value = getattr(morph, item.name)
        if isinstance(value, np.ndarray) and value.shape[-2:] == shape:
            cropped[item.name] = value[..., jj[:, None], ii[None, :]]
    return dataclasses.replace(morph, **cropped)


def window_keep(window: ObstacleWindow, ring) -> np.ndarray:
    """The domain's kept (non-ring) columns, cropped to ``window``: a
    building in the domain's ring is dropped, one at a window's seam is
    kept."""
    ring_y, ring_x = ring
    jj, ii = window.rows(), window.columns()
    rows = (jj >= ring_y) & (jj < window.ny - ring_y)
    columns = (ii >= ring_x) & (ii < window.nx - ring_x)
    return rows[:, None] & columns[None, :]


#: The attach's outputs on a state, swapped per window by configure_window.
_ATTACHED = ("_obstacles", "_obstacles_receipt", "_obstacle_heat",
             "_obstacle_scalars", "_obstacle_diffusion", "_obstacle_facets")


def configure_window(state, spec, cfg, geography=None) -> None:
    """Point a split run's slab or tile state at its window of the domain.

    ``spec`` is the window's ``tilestream.spec.TileSpec``.  The lists of
    the window the state served before are kept and come back when it
    serves that window again (a streamed buffer serves several tiles); a
    window not seen yet attaches at its first stage.  Off, nothing.
    ``geography`` is the domain's gatherable geography (a mapping or host
    store): ``obstacle_heat_opt = 2`` takes the domain's level heights from
    it once (woof.core.obstacle_facets.domain_heights), for the facets' rays.
    """
    if not int(getattr(cfg, "obstacle_opt", 0) or 0):
        return
    if (int(getattr(cfg, "obstacle_heat_opt", 0) or 0) == 2
            and getattr(state, "_obstacle_domain_heights", None) is None):
        from woof.core.obstacle_facets import domain_heights
        state._obstacle_domain_heights = domain_heights(geography, state, spec)
    window = ObstacleWindow(int(spec.cj0), int(spec.ci0), int(spec.cny),
                            int(spec.cnx), int(spec.ny), int(spec.nx),
                            *(int(getattr(spec, name, 0))
                              for name in ("i0", "i1", "j0", "j1")))
    current = getattr(state, "_obstacle_window", None)
    if current == window:
        return
    held = getattr(state, "_obstacle_windows", None)
    if held is None:
        held = state._obstacle_windows = {}
    if (current is not None
            and getattr(state, "_obstacles", False) is not False):
        held[current] = tuple(getattr(state, name, None)
                              for name in _ATTACHED)
    state._obstacle_window = window
    if window in held:
        for name, value in zip(_ATTACHED, held[window]):
            setattr(state, name, value)
    else:
        state._obstacles = False


def attach(state, cfg, morph=None) -> ObstacleFaces | None:
    """Build and keep the domain's obstacle faces (``state._obstacles``).

    ``morph`` defaults to ``cfg.obstacle_file``.  A morphology with no
    obstacles attaches ``None``: nothing launches.
    """
    import cupy as cp

    if not getattr(cfg, "obstacle_opt", 0):
        state._obstacles = None
        state._obstacle_heat = None
        state._obstacle_scalars = None
        state._obstacle_diffusion = None
        state._obstacle_facets = None
        return None
    digest = None
    if morph is None:
        from pathlib import Path

        from woof.file_digest import sha256_file
        from woof.static.buildings import read_product
        path = Path(cfg.obstacle_file)
        digest = sha256_file(path, block_bytes=1024 * 1024)
        morph = read_product(path)
        if sha256_file(path, block_bytes=1024 * 1024) != digest:
            raise RuntimeError(f"obstacle_file {str(path)!r} changed while "
                               "it was read")
    # A restored domain loads the product its checkpoint bound
    # (woof.io.restart._require_physics_setup_match pins the digest).
    expected = getattr(state, "_obstacles_expected_sha256", None)
    if expected is not None and digest != expected:
        raise RuntimeError(
            f"obstacle_file {str(cfg.obstacle_file)!r} is not the buildings "
            "product the checkpoint this domain resumed from was written "
            f"with (sha256 {digest} != {expected})")
    periodic_x = not (cfg.open_x or cfg.specified or cfg.nested)
    periodic_y = not (cfg.open_y or cfg.specified or cfg.nested)
    ring = _boundary_ring(cfg)
    window = getattr(state, "_obstacle_window", None)
    domain = (morph, ring, periodic_x, periodic_y)
    if window is not None:
        # A split run's slab or tile (configure_window): the domain's
        # product and boundary ring cropped to the window.  The window's
        # array never wraps, so its outer faces clamp, as every other
        # stencil does at a seam; only halo cells see that.
        if tuple(morph.shape) != (window.ny, window.nx):
            raise ValueError(f"buildings product is {morph.shape}, the "
                             f"domain mass grid is {(window.ny, window.nx)}")
        ring = window_keep(window, ring)
        morph = window_morphology(morph, window)
        periodic_x = periodic_y = False
    z_w = layer_heights(state)
    fu, fv, fw, receipt = build_coefficients(
        morph, z_w, cfg, periodic_x=periodic_x,
        periodic_y=periodic_y, ring=ring)
    counts = (fu[0].size, fv[0].size, fw[0].size)
    # product_sha256 is the bytes of the product this domain loaded (None
    # for a morphology handed in memory); checkpoints bind it
    # (woof.io.restart.physics_setup_identity).
    receipt.update(sources=list(getattr(morph, "sources", ())),
                   option=int(cfg.obstacle_opt), product_sha256=digest)
    state._obstacle_heat = None
    state._obstacle_scalars = None
    state._obstacle_diffusion = None
    state._obstacle_facets = None
    if sum(counts) == 0:
        state._obstacles = None
        state._obstacles_receipt = receipt
        if int(getattr(cfg, "obstacle_heat_opt", 0)) == 2:
            # Refuses records a checkpoint carried for facets this domain
            # does not have.
            from woof.core import obstacle_facets
            obstacle_facets.attach(state, cfg, None)
        return None
    if int(cfg.obstacle_opt) == 2:
        # obstacle_opt = 2: chem rows kept out of the solid cells
        # (woof.core.obstacle_scalars), from the same solid mask.
        from woof.core import obstacle_scalars
        _, solid, _ = _solid_cells(morph, z_w, cfg, ring)
        walls = obstacle_scalars.attach(state, cfg, solid,
                                        periodic_x=periodic_x,
                                        periodic_y=periodic_y)
        receipt["scalars"] = walls.receipt
    if getattr(cfg, "obstacle_diffusion_opt", 0):
        # obstacle_diffusion_opt = 1: the LES closure's scalar fluxes closed
        # at the solid cells' faces (woof.core.obstacle_diffusion).
        from woof.core import obstacle_diffusion
        _, solid, _ = _solid_cells(morph, z_w, cfg, ring)
        closed = obstacle_diffusion.build(solid > 0, periodic_x=periodic_x,
                                          periodic_y=periodic_y)
        receipt["diffusion"] = closed.receipt
        state._obstacle_diffusion = closed.upload()
    if getattr(cfg, "obstacle_heat_opt", 0):
        cells = build_heat_cells(
            morph, z_w, cfg, periodic_x=periodic_x, periodic_y=periodic_y,
            ring=ring)
        receipt["heat"] = cells.receipt
        if cells.count:
            state._obstacle_heat = cells.upload()
        if int(cfg.obstacle_heat_opt) == 2:
            # obstacle_heat_opt = 2: the surfaces are facets with live
            # temperatures (woof.core.obstacle_facets).
            from woof.core import obstacle_facets
            _, solid, _ = _solid_cells(morph, z_w, cfg, ring)
            rays = None
            if window is not None:
                # The rays cross the whole domain: its solid mask and level
                # heights, so a window's facets see what the resident's do.
                heights = getattr(state, "_obstacle_domain_heights", None)
                if heights is None:
                    raise RuntimeError(
                        "obstacle_heat_opt = 2 on a split grid needs the "
                        "domain's level heights (configure_window with the "
                        "domain geography)")
                d_morph, d_ring, d_px, d_py = domain
                _, d_solid, _ = _solid_cells(d_morph, heights, cfg, d_ring)
                rays = (heights, d_solid, d_px, d_py)
            facets = obstacle_facets.attach(
                state, cfg, state._obstacle_heat, z_w=z_w, solid=solid,
                periodic=(periodic_x, periodic_y), window=window, domain=rays)
            if facets is not None:
                receipt["facets"] = facets.receipt
    cat = lambda n: cp.asarray(np.concatenate([fu[n], fv[n], fw[n]]))
    faces = ObstacleFaces(face=cat(0), a=cat(1), b=cat(2), counts=counts,
                          receipt=receipt)
    faces.periodic = (periodic_x, periodic_y)
    state._obstacles = faces
    state._obstacles_receipt = receipt
    return faces


@cuda_cache(maxsize=None)
def _kernel():
    from woof.core.kernels import load_module_no_ftz
    return load_module_no_ftz("obstacle_drag", no_fmad=True).get_function(
        "obstacle_drag")


def apply(state, cfg, ru, rv) -> None:
    """Add the obstacle tendency to this RK stage's ``ru_t/rv_t/rw_t``."""
    if not getattr(cfg, "obstacle_opt", 0):
        return
    faces = getattr(state, "_obstacles", False)
    if faces is False:
        faces = attach(state, cfg)
    if faces is None:
        return
    nz, ny, nx = state.p.shape
    nu, nv, nw = faces.counts
    total = nu + nv + nw
    mut = state.total_mu()
    # rw_t is the tendency of W = C(mu) w / msft in both numerics (the
    # Coriolis kernel, the uncoupling and advance_w all read it so), so the
    # w momentum always carries the map factor.  Only physics differs in
    # strict mode, where it goes through held slots divided later.
    divides = bool(state.has_msf)
    msft = state.msft if state.has_msf else mut
    periodic_x, periodic_y = faces.periodic
    _kernel()(((total + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
        np.int32(nx), np.int32(ny), np.int32(nz), np.int32(nu),
        np.int32(nv), np.int32(nw), np.int32(periodic_x),
        np.int32(periodic_y), np.float32(cfg.dt), faces.face, faces.a,
        faces.b, state.u, state.v, state.w, ru, rv, mut, state.c1f,
        state.c2f, msft, np.int32(divides), state.ru_t, state.rv_t,
        state.rw_t))


# ---- Heat exchange (obstacle_heat_opt = 1) ---------------------------------

#: The surfaces of one heated cell, in the kernel's order: the facades to
#: the -x, +x, -y and +y sides, then the roof below.
HEAT_FACES = ("x-", "x+", "y-", "y+", "roof")


@dataclass
class HeatCells:
    """The fluid cells that exchange heat with obstacle surfaces.

    ``cell`` holds flat mass-grid indices ``(k*ny + j)*nx + i``; ``ts`` the
    surface temperatures (K), five per cell in :data:`HEAT_FACES` order, 0
    where that side has no surface; ``dz`` the cell's base-state layer
    thickness.  The host arrays are the truth: edit ``ts`` (an idealised
    case heating one wall) and call :meth:`upload`.
    """

    cell: np.ndarray
    ts: np.ndarray
    dz: np.ndarray
    receipt: dict = field(default_factory=dict)
    device: tuple | None = None
    #: A device (count, 5) array the kernel writes each face's flux into
    #: (W m-2, BEP's sign: positive into the surface) when set.
    flux_out: object = None

    @property
    def count(self) -> int:
        return int(self.cell.size)

    def upload(self) -> "HeatCells":
        import cupy as cp
        self.device = (cp.asarray(self.cell.astype(np.int32)),
                       cp.asarray(np.ascontiguousarray(self.ts, np.float32)),
                       cp.asarray(self.dz.astype(np.float32)))
        return self


def build_heat_cells(morph, z_w, cfg, *, periodic_x: bool, periodic_y: bool,
                     ring=0) -> HeatCells:
    """Host list of heated cells: fluid cells with a solid neighbour across
    an x or y face (a facade) or directly below (a roof).

    The ground, ceilings under overhangs and the sub-grid facades inside
    porous cells exchange nothing.  Facades take
    ``cfg.obstacle_wall_temperature``, roofs ``cfg.obstacle_roof_temperature``.
    """
    nzp1, ny, nx = z_w.shape
    _, solid, _ = _solid_cells(morph, z_w, cfg, ring)
    dz = np.diff(z_w, axis=0)
    fluid = solid == 0
    sides = np.stack([
        _shift(solid, -1, 2, periodic_x), _shift(solid, 1, 2, periodic_x),
        _shift(solid, -1, 1, periodic_y), _shift(solid, 1, 1, periodic_y),
        _shift(solid, -1, 0, False)], axis=-1) > 0
    sides &= fluid[..., None]
    hit = sides.any(axis=-1)
    cell = np.flatnonzero(hit.ravel())
    faces = sides.reshape(-1, len(HEAT_FACES))[cell]
    temperature = np.array([cfg.obstacle_wall_temperature] * 4
                           + [cfg.obstacle_roof_temperature], np.float64)
    ts = np.where(faces, temperature[None], 0.0).astype(np.float32)
    dzc = dz.ravel()[cell].astype(np.float32)
    k = cell // (ny * nx)
    layer = dz.ravel()[cell]
    wall_x = float((faces[:, 0:2].sum(axis=1) * layer).sum()) * cfg.dy
    wall_y = float((faces[:, 2:4].sum(axis=1) * layer).sum()) * cfg.dx
    receipt = dict(
        heated_cells=int(cell.size),
        facade_faces=int(faces[:, :4].sum()), roof_faces=int(faces[:, 4].sum()),
        facade_area_m2=float(wall_x + wall_y),
        roof_area_m2=float(faces[:, 4].sum() * cfg.dx * cfg.dy),
        wall_temperature_k=float(cfg.obstacle_wall_temperature),
        roof_temperature_k=float(cfg.obstacle_roof_temperature),
        levels=[int(k.min()), int(k.max())] if cell.size else [])
    return HeatCells(cell=cell.astype(np.int32), ts=ts, dz=dzc,
                     receipt=receipt)


@cuda_cache(maxsize=None)
def _heat_module():
    from woof.core.kernels import load_module_no_ftz
    return load_module_no_ftz("obstacle_heat", no_fmad=True)


def apply_heat(state, cfg, *, final: bool = False) -> None:
    """Add the obstacle surfaces' sensible heat to this RK stage's
    ``rth_t`` (after the stage's advection; see the kernel's header).
    ``final`` marks the step's last RK stage, after which
    ``obstacle_heat_opt = 2`` steps its facets' slabs."""
    if not getattr(cfg, "obstacle_heat_opt", 0):
        return
    cells = getattr(state, "_obstacle_heat", False)
    if cells is False:
        attach(state, cfg)
        cells = state._obstacle_heat
    if cells is None:
        return
    if int(cfg.obstacle_heat_opt) == 2:
        from woof.core import obstacle_facets
        obstacle_facets.apply(state, cfg, cells, final=final)
        return
    nz, ny, nx = state.p.shape
    cell, ts, dzc = cells.device
    thb = state.thb
    theta_m = bool(getattr(state, "use_theta_m", 0)) and state.qv is not None
    qv = state.qv if theta_m else state.thp
    divides = bool(state.has_msf)
    flux_out = cells.flux_out
    _heat_module().get_function("obstacle_heat")(
        ((cells.count + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(cells.count), np.int32(nx), np.int32(ny),
            np.int32(thb.ndim == 3), np.int32(theta_m),
            np.float32(cfg.dx), np.float32(cfg.dy), np.float32(cfg.dt),
            np.float32(cfg.obstacle_wall_z0), cell, ts, dzc, thb, state.thp,
            qv, state.p, state.alt, state.u, state.v, state.dnw, state.msft,
            np.int32(divides), state.rth_t,
            0 if flux_out is None else flux_out))


def heat_flux_probe(kind, dz, z0, ua, va, pt, ps, da, dt):
    """The kernel's two BEP flux laws on device, element by element (the
    Fortran oracle test): kind 0 = flux_wall, 1 = flux_flat (W m-2)."""
    import cupy as cp
    arrays = [cp.asarray(np.ascontiguousarray(a, np.float32))
              for a in (dz, z0, ua, va, pt, ps, da, dt)]
    kind = cp.asarray(np.ascontiguousarray(kind, np.int32))
    n = int(kind.size)
    out = cp.zeros(n, cp.float32)
    _heat_module().get_function("obstacle_heat_flux_probe")(
        ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
        (np.int32(n), kind, *arrays, out))
    return cp.asnumpy(out)


__all__ = ["HEAT_FACES", "HeatCells", "KARMAN", "OBSTACLE_OPTIONS",
           "ObstacleFaces", "ObstacleWindow", "apply", "apply_heat", "attach",
           "build_coefficients", "build_heat_cells", "configure_window",
           "heat_flux_probe", "layer_heights", "window_keep",
           "window_morphology"]
