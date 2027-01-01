"""The dry anelastic LES leaf (woof's own, opt-in research tier; not WRF).

Equations (Lipps and Hemler 1982, dry, no Coriolis):

    du/dt  = -(1/rho0) div(rho0 u u) - grad pi + b k + D(u)
    dth/dt = -(1/rho0) div(rho0 u th') - w dth0/dz + D(th')
    div(rho0 u) = 0,        b = g th' / th0

on the C-grid of a domain periodic in x and y, flat ground, a rigid lid
(w = 0 at the bottom and the top), the base state ``th0(z)`` in hydrostatic
balance and ``rho0(z)`` from it.  ``pi`` is the pressure perturbation over
``rho0`` and is the Lagrange multiplier of the constraint
(:class:`woof.core.anelastic.poisson.AnelasticPoisson`).

* Time: the Wicker-Skamarock RK3 (dt/3, dt/2, dt) of WRF's dycore; every
  stage ends with a projection, so each stage's winds keep div(rho0 u) = 0.
* Advection: flux form, the transported quantity interpolated to the
  faces with WRF's default orders (5th-order upwind horizontally, 3rd-order
  upwind vertically, 2nd order at the rows next to the ground and the lid),
  the transporting velocity averaged to second order.
* Mixing: Smagorinsky-Lilly (Cs, Prandtl 1/3), down-gradient with a
  cell-centred eddy viscosity; the ground takes a prescribed kinematic heat
  flux (K m/s) and no momentum flux (free slip).

Everything is an array expression over the fields, so CUDA and Metal (the
CuPy facade) run the same device code.  Exact mode refuses the leaf by
name: there are no WRF words to match.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from woof.core.anelastic.poisson import AnelasticPoisson, MaskedProjection

G = 9.81
CP = 1004.0
RD = 287.0
P00 = 1.0e5


class AnelasticRefused(ValueError):
    """A configuration the anelastic leaf refuses by name."""


@dataclass(frozen=True)
class AnelasticConfig:
    """The leaf's settings (its own; the compressible RunConfig is not read)."""

    nx: int
    ny: int
    dx: float
    dy: float
    z_w: tuple          # w-level heights (m), nz + 1, from 0
    dt: float
    theta0: tuple       # base potential temperature at the mass levels (K)
    p_surface: float = 1.0e5
    smagorinsky: float = 0.18
    prandtl: float = 1.0 / 3.0
    surface_heat_flux: float = 0.0     # kinematic, K m/s
    sgs: bool = True
    #: A constant kinematic viscosity (m2/s) in place of Smagorinsky-Lilly
    #: (the verification cases; 0 = Smagorinsky), diffusivity viscosity / Pr.
    viscosity: float = 0.0
    #: A constant surface drag coefficient: the lowest layer loses the
    #: kinematic stress Cd |V| u over its thickness (WRF's isfflx = 0
    #: tke_drag_coefficient); 0 = a free-slip ground.
    drag_coefficient: float = 0.0
    #: Passive tracers (mixing ratios, per kg of air) and their sources:
    #: ``(tracer, k, j, i, rate)``, rate in mixing ratio per second in that
    #: cell.  Transported and mixed as theta' is.
    tracers: int = 0
    tracer_sources: tuple = ()
    #: The walls' roughness length (m): an open face beside a wall or over
    #: a roof takes the log-law stress (kappa / ln(d / z0))^2 |U| / spacing
    #: per wall, d half the spacing (the compressible obstacle_opt wall law,
    #: woof.core.obstacles, obstacle_wall_z0).  Only with obstacles.
    wall_z0: float = 0.01

    def __post_init__(self):
        from woof.correct_mode import exact_run
        if exact_run():
            raise AnelasticRefused(
                "the anelastic LES leaf (woof.core.anelastic) is woof's own "
                "equation set with no WRF reference, so exact mode "
                "(physics.mode = 'exact', or a strict GPUWM_WRF_EXACT=1 process) "
                "refuses it; run correct mode")
        z = np.asarray(self.z_w, float)
        if z.ndim != 1 or z.size < 3 or z[0] != 0.0 or np.any(np.diff(z) <= 0):
            raise AnelasticRefused("z_w must rise from 0 with at least 2 layers")
        if len(self.theta0) != z.size - 1:
            raise AnelasticRefused("theta0 needs one value per layer")
        for name in ("dx", "dy", "dt"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise AnelasticRefused(f"{name} must be positive")
        if self.nx < 6 or self.ny < 6:
            raise AnelasticRefused("the 5th-order stencil needs nx, ny >= 6")


def base_state(cfg: AnelasticConfig):
    """(theta0, rho0 at the mass levels, theta0 and rho0 at the w levels),
    float64, hydrostatic: d(exner)/dz = -g / (cp theta0)."""
    z_w = np.asarray(cfg.z_w, np.float64)
    zm = 0.5 * (z_w[1:] + z_w[:-1])
    th = np.asarray(cfg.theta0, np.float64)
    thw = np.empty(z_w.size)
    thw[1:-1] = 0.5 * (th[1:] + th[:-1])
    thw[0], thw[-1] = th[0], th[-1]
    exner_w = np.empty(z_w.size)
    exner_w[0] = (cfg.p_surface / P00) ** (RD / CP)
    for k in range(z_w.size - 1):
        exner_w[k + 1] = exner_w[k] - G * (z_w[k + 1] - z_w[k]) / (CP * th[k])
    exner = exner_w[:-1] - G * (zm - z_w[:-1]) / (CP * th)
    rho = P00 * exner ** (CP / RD - 1.0) / (RD * th)
    rhow = P00 * exner_w ** (CP / RD - 1.0) / (RD * thw)
    return th, rho, thw, rhow


@dataclass
class AnelasticState:
    u: object           # (nz, ny, nx) west faces
    v: object           # (nz, ny, nx) south faces
    w: object           # (nz + 1, ny, nx) w levels
    theta: object       # (nz, ny, nx) theta'
    pi: object          # (nz, ny, nx) the last stage's pressure
    tracer: object = None   # (ntracer, nz, ny, nx) or None
    time: float = 0.0
    steps: int = 0


# ---- interpolation to faces --------------------------------------------------

def _upwind5(cp, phi, vel, axis):
    """phi at the faces between index i-1 and i along a periodic ``axis``
    (the face index is i), 5th-order upwind for the face velocity ``vel``."""
    r = lambda s: cp.roll(phi, s, axis)
    p_m3, p_m2, p_m1, p_0, p_p1, p_p2 = r(3), r(2), r(1), phi, r(-1), r(-2)
    f6 = (37.0 * (p_0 + p_m1) - 8.0 * (p_p1 + p_m2) + (p_p2 + p_m3)) / 60.0
    corr = ((p_p2 - p_m3) - 5.0 * (p_p1 - p_m2) + 10.0 * (p_0 - p_m1)) / 60.0
    return f6 - cp.sign(vel) * corr


def _upwind3_vertical(cp, phi, vel):
    """phi at the interior w levels 1..nz-1 (between layers k-1 and k) for
    the level velocity ``vel`` (nz - 1 levels): 3rd-order upwind, 2nd order
    next to the ground and the lid."""
    nz = phi.shape[0]
    out = 0.5 * (phi[1:] + phi[:-1])
    if nz >= 4:
        k = slice(1, nz - 2)    # levels 2..nz-2: phi[k-2..k+1] exist
        pm2, pm1, p0, pp1 = phi[0:nz - 3], phi[1:nz - 2], phi[2:nz - 1], phi[3:nz]
        f4 = (7.0 * (p0 + pm1) - (pp1 + pm2)) / 12.0
        corr = ((pp1 - pm2) - 3.0 * (p0 - pm1)) / 12.0
        out[k] = f4 + cp.sign(vel[k]) * corr
    return out


# ---- the wall law ---------------------------------------------------------------

KARMAN = 0.4
WALL_MIN_D_OVER_Z0 = 10.0


def _wall_coefficients(solid, cfg, dz):
    """Per open face, the sum over its walls of (kappa / ln(d / z0))^2 /
    spacing: u faces beside a wall in y or over a roof, v faces beside a
    wall in x or over a roof, w faces beside a wall in x or y (the
    compressible obstacle_opt wall law, woof.core.obstacles)."""
    import cupy as cp
    z0 = float(cfg.wall_z0)

    def coef(spacing):
        spacing = np.asarray(spacing, np.float64)
        d = 0.5 * spacing
        if np.any(d < WALL_MIN_D_OVER_Z0 * z0):
            raise AnelasticRefused(
                f"wall_z0 = {z0:g} m is too rough for a {float(np.min(spacing)):g} m "
                f"spacing: the wall law needs half the spacing to be at least "
                f"{WALL_MIN_D_OVER_Z0:g} z0")
        return (KARMAN / np.log(d / z0)) ** 2 / spacing

    s = np.asarray(solid, bool)
    nz = s.shape[0]
    shut_u = s | np.roll(s, 1, 2)
    shut_v = s | np.roll(s, 1, 1)
    shut_w = np.zeros((nz + 1,) + s.shape[1:], bool)
    shut_w[1:-1] = s[1:] | s[:-1]
    cz = coef(dz)[:, None, None]

    def roofs(shut):
        under = np.zeros_like(shut)
        under[1:] = shut[:-1]
        return under * cz

    cu = ((np.roll(shut_u, 1, 1).astype(float) + np.roll(shut_u, -1, 1)) * coef(cfg.dy)
          + roofs(shut_u)) * ~shut_u
    cv = ((np.roll(shut_v, 1, 2).astype(float) + np.roll(shut_v, -1, 2)) * coef(cfg.dx)
          + roofs(shut_v)) * ~shut_v
    cw = ((np.roll(shut_w, 1, 2).astype(float) + np.roll(shut_w, -1, 2)) * coef(cfg.dx)
          + (np.roll(shut_w, 1, 1).astype(float) + np.roll(shut_w, -1, 1)) * coef(cfg.dy)) * ~shut_w
    cw[0] = cw[-1] = 0.0
    f = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))
    return f(cu), f(cv), f(cw)


# ---- the leaf -----------------------------------------------------------------

@dataclass
class AnelasticLeaf:
    cfg: AnelasticConfig
    poisson: AnelasticPoisson
    rho: object
    rhow: object
    theta0: object
    theta0w: object
    dz: object
    dzw: object
    dthdz: object
    receipt: dict = field(default_factory=dict)
    #: The projection: the unmasked solver, or a MaskedProjection with
    #: resolved obstacles (solid cells, walls that do not leak).
    projection: object = None
    solid: object = None
    solid_sha256: str = ""
    #: The wall-law coefficients per face (u, v, w; 1/m, summed over the
    #: face's walls), or None without obstacles.
    wall: object = None

    @classmethod
    def build(cls, cfg: AnelasticConfig, solid=None):
        """``solid`` an optional (nz, ny, nx) bool mask of obstacle cells."""
        import cupy as cp
        th, rho, thw, rhow = base_state(cfg)
        z_w = np.asarray(cfg.z_w, np.float64)
        zm = 0.5 * (z_w[1:] + z_w[:-1])
        dzw = np.ones(z_w.size)
        dzw[1:-1] = np.diff(zm)
        dthdz = np.zeros(th.size)
        if th.size > 1:
            dthdz = np.gradient(th, zm)
        f = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))
        poisson = AnelasticPoisson.build(cfg.nx, cfg.ny, cfg.dx, cfg.dy, z_w, rho, rhow)
        leaf = cls(cfg=cfg, poisson=poisson, rho=f(rho), rhow=f(rhow), theta0=f(th),
                   theta0w=f(thw), dz=f(np.diff(z_w)), dzw=f(dzw), dthdz=f(dthdz),
                   receipt=dict(equations="anelastic (Lipps-Hemler), dry",
                                advection="5th/3rd-order upwind flux form",
                                mixing="Smagorinsky-Lilly" if cfg.sgs else "none"),
                   projection=poisson)
        if solid is not None:
            import hashlib
            mask = np.ascontiguousarray(np.asarray(solid, bool))
            if mask.shape != (z_w.size - 1, cfg.ny, cfg.nx):
                raise AnelasticRefused(f"the solid mask is {mask.shape}, the grid "
                                       f"{(z_w.size - 1, cfg.ny, cfg.nx)}")
            if mask.any():
                leaf.projection = MaskedProjection(poisson, mask)
                leaf.solid = cp.asarray(mask)
                leaf.solid_sha256 = hashlib.sha256(mask.tobytes()).hexdigest()
                leaf.receipt["solid_cells"] = int(mask.sum())
                leaf.wall = _wall_coefficients(mask, cfg, np.diff(z_w))
                leaf.receipt["wall_faces"] = int(sum(int((c > 0).sum()) for c in
                                                     (cp.asnumpy(x) for x in leaf.wall)))
        return leaf

    def zeros(self) -> AnelasticState:
        import cupy as cp
        c = self.cfg
        nz = len(c.z_w) - 1
        z = lambda n: cp.zeros((n, c.ny, c.nx), cp.float32)
        tracer = (cp.zeros((c.tracers, nz, c.ny, c.nx), cp.float32)
                  if c.tracers else None)
        return AnelasticState(u=z(nz), v=z(nz), w=z(nz + 1), theta=z(nz), pi=z(nz),
                              tracer=tracer)

    # ---- tendencies ----------------------------------------------------------
    def _flux_div_h(self, cp, q_x, q_y, ux, vy):
        """(1/rho0) div_h(rho0 ...) of the face fluxes: q_x along x on the
        x faces of the control volume (index i: between i-1 and i), q_y
        along y; rho0 is constant on a level, so it cancels horizontally."""
        c = self.cfg
        return -((cp.roll(ux * q_x, -1, 2) - ux * q_x) / np.float32(c.dx)
                 + (cp.roll(vy * q_y, -1, 1) - vy * q_y) / np.float32(c.dy))

    def _advect_scalar(self, cp, phi, u, v, w):
        """-(1/rho0) div(rho0 u phi), 5th/3rd-order upwind flux form."""
        nz = phi.shape[0]
        out = self._flux_div_h(cp, _upwind5(cp, phi, u, 2), _upwind5(cp, phi, v, 1), u, v)
        fz = cp.zeros((nz + 1,) + phi.shape[1:], cp.float32)
        fz[1:-1] = self.rhow[1:-1, None, None] * w[1:-1] * _upwind3_vertical(cp, phi, w[1:-1])
        return out - (fz[1:] - fz[:-1]) / (self.dz[:, None, None] * self.rho[:, None, None])

    def tracer_tendencies(self, s: AnelasticState):
        """The tracers' advection, mixing (theta's diffusivity) and sources."""
        import cupy as cp
        c = self.cfg
        out = cp.stack([self._advect_scalar(cp, q, s.u, s.v, s.w) for q in s.tracer])
        kh = getattr(self, "_kh", None)
        if kh is not None:
            for n in range(c.tracers):
                out[n] += self._diffuse(cp, s.tracer[n], kh)
        for n, k, j, i, rate in c.tracer_sources:
            out[int(n), int(k), int(j), int(i)] += np.float32(rate)
        return out

    def tendencies(self, s: AnelasticState):
        import cupy as cp
        c = self.cfg
        nz = s.theta.shape[0]
        rho = self.rho[:, None, None]
        rhow = self.rhow[:, None, None]
        dz = self.dz[:, None, None]
        dzw = self.dzw[:, None, None]
        u, v, w, th = s.u, s.v, s.w, s.theta
        half = np.float32(0.5)

        # Scalars (theta') on the mass points: faces u (x), v (y), w (z).
        tth = self._advect_scalar(cp, th, u, v, w)
        tth -= half * (w[1:] + w[:-1]) * self.dthdz[:, None, None]
        fz = cp.zeros((nz + 1,) + th.shape[1:], cp.float32)

        # u on the x faces: fluxes at the mass points (x), corners (y), and
        # the (x-face, w-level) edges (z).
        # along x the control volume's faces are the mass points i-1 and i
        ux = half * (u + cp.roll(u, 1, 2))                   # at mass i-1 (face of u_i's cell, west)
        qx = _upwind5(cp, u, ux, 2)
        vy = half * (v + cp.roll(v, 1, 2))                   # v at the corner (i-1/2, j-1/2)
        qy = _upwind5(cp, u, vy, 1)
        tu = self._flux_div_h(cp, qx, qy, ux, vy)
        wu = half * (w + cp.roll(w, 1, 2))                   # w at (x face, level)
        fzu = cp.zeros_like(fz)
        fzu[1:-1] = rhow[1:-1] * wu[1:-1] * _upwind3_vertical(cp, u, wu[1:-1])
        tu -= (fzu[1:] - fzu[:-1]) / (dz * rho)

        # v on the y faces.
        uy = half * (u + cp.roll(u, 1, 1))                   # u at the corner
        qx = _upwind5(cp, v, uy, 2)
        vv = half * (v + cp.roll(v, 1, 1))                   # at mass j-1
        qy = _upwind5(cp, v, vv, 1)
        tv = self._flux_div_h(cp, qx, qy, uy, vv)
        wv = half * (w + cp.roll(w, 1, 1))
        fzv = cp.zeros_like(fz)
        fzv[1:-1] = rhow[1:-1] * wv[1:-1] * _upwind3_vertical(cp, v, wv[1:-1])
        tv -= (fzv[1:] - fzv[:-1]) / (dz * rho)

        # w on the levels (interior 1..nz-1): horizontal fluxes at the
        # (x face, level) and (y face, level) edges, vertical at the mass
        # points.
        ul = cp.zeros_like(w)
        vl = cp.zeros_like(w)
        ul[1:-1] = half * (u[1:] + u[:-1])
        vl[1:-1] = half * (v[1:] + v[:-1])
        tw = self._flux_div_h(cp, _upwind5(cp, w, ul, 2), _upwind5(cp, w, vl, 1), ul, vl)
        wc = half * (w[1:] + w[:-1])                          # at the mass points
        fm = rho * wc * wc                                    # 2nd order at the mass points
        tw[1:-1] -= (fm[1:] - fm[:-1]) / (dzw[1:-1] * rhow[1:-1])
        tw[1:-1] += np.float32(G) * half * (th[1:] + th[:-1]) / self.theta0w[1:-1, None, None]
        tw[0] = 0.0
        tw[-1] = 0.0

        if c.sgs:
            self._mixing(cp, s, tu, tv, tw, tth)
        else:
            self._surface(cp, tth)
        return tu, tv, tw, tth

    def _surface(self, cp, tth):
        c = self.cfg
        if c.surface_heat_flux:
            heat = np.float32(c.surface_heat_flux) * self.rhow[0] / (self.rho[0] * self.dz[0])
            if self.solid is not None:
                heat = heat * (~self.solid[0])     # the ground under a building is not heated
            tth[0] += heat

    def _diffuse(self, cp, phi, k):
        """div(K grad phi) for a mass-point field (periodic x, y), no flux
        through the ground, the lid or a wall."""
        c = self.cfg
        half = np.float32(0.5)
        dx, dy = np.float32(c.dx), np.float32(c.dy)
        rho = self.rho[:, None, None]
        rhow = self.rhow[:, None, None]
        dz = self.dz[:, None, None]
        dzw = self.dzw[:, None, None]
        kx = half * (k + cp.roll(k, 1, 2))
        ky = half * (k + cp.roll(k, 1, 1))
        fx = kx * (phi - cp.roll(phi, 1, 2)) / dx
        fy = ky * (phi - cp.roll(phi, 1, 1)) / dy
        kz = half * (k[1:] + k[:-1])
        fz = cp.zeros((phi.shape[0] + 1,) + phi.shape[1:], cp.float32)
        fz[1:-1] = rhow[1:-1] * kz * (phi[1:] - phi[:-1]) / dzw[1:-1]
        if self.solid is not None:
            m = self.projection
            fx = fx * m.open_u
            fy = fy * m.open_v
            fz = fz * m.open_w
        out = (cp.roll(fx, -1, 2) - fx) / dx + (cp.roll(fy, -1, 1) - fy) / dy
        return out + (fz[1:] - fz[:-1]) / (dz * rho)

    def _wall_stress(self, cp, s, tu, tv, tw):
        """The log-law stress of the walls and roofs on the open faces next
        to them, in the compressible obstacles' bounded form: the face's
        momentum loses k / (1 + k dt) of itself, k = c |U|."""
        half = np.float32(0.5)
        dt = np.float32(self.cfg.dt)
        uc = half * (s.u + cp.roll(s.u, -1, 2))
        vc = half * (s.v + cp.roll(s.v, -1, 1))
        wc = half * (s.w[1:] + s.w[:-1])
        speed = cp.sqrt(uc * uc + vc * vc + wc * wc)             # at the mass points
        su = half * (speed + cp.roll(speed, 1, 2))
        sv = half * (speed + cp.roll(speed, 1, 1))
        sw = cp.zeros_like(s.w)
        sw[1:-1] = half * (speed[1:] + speed[:-1])
        cu, cv, cw = self.wall
        for vel, ten, c, sp in ((s.u, tu, cu, su), (s.v, tv, cv, sv), (s.w, tw, cw, sw)):
            k = c * sp
            ten -= k / (np.float32(1.0) + k * dt) * vel

    def _drag(self, cp, s, tu, tv):
        """The constant-Cd surface stress on the lowest layer's u and v."""
        half = np.float32(0.5)
        u0, v0 = s.u[0], s.v[0]
        vu = half * half * (v0 + cp.roll(v0, -1, 0) + cp.roll(v0, 1, 1)
                            + cp.roll(cp.roll(v0, -1, 0), 1, 1))       # v at the u faces
        uv = half * half * (u0 + cp.roll(u0, -1, 1) + cp.roll(u0, 1, 0)
                            + cp.roll(cp.roll(u0, -1, 1), 1, 0))       # u at the v faces
        scale = np.float32(self.cfg.drag_coefficient) * self.rhow[0] / (self.rho[0] * self.dz[0])
        tu[0] -= scale * cp.sqrt(u0 * u0 + vu * vu) * u0
        tv[0] -= scale * cp.sqrt(v0 * v0 + uv * uv) * v0

    def _mixing(self, cp, s, tu, tv, tw, tth):
        """Smagorinsky-Lilly, down-gradient, the ground free-slip with the
        prescribed heat flux, no flux through the lid."""
        c = self.cfg
        dx, dy = np.float32(c.dx), np.float32(c.dy)
        dz = self.dz[:, None, None]
        dzw = self.dzw[:, None, None]
        rho = self.rho[:, None, None]
        rhow = self.rhow[:, None, None]
        u, v, w, th = s.u, s.v, s.w, s.theta
        half = np.float32(0.5)
        # strain at the mass points (centred differences)
        dudx = (cp.roll(u, -1, 2) - u) / dx
        dvdy = (cp.roll(v, -1, 1) - v) / dy
        dwdz = (w[1:] - w[:-1]) / dz
        uc = half * (u + cp.roll(u, -1, 2))
        vc = half * (v + cp.roll(v, -1, 1))
        dudy = (cp.roll(uc, -1, 1) - cp.roll(uc, 1, 1)) / (2 * dy)
        dvdx = (cp.roll(vc, -1, 2) - cp.roll(vc, 1, 2)) / (2 * dx)
        s2 = 2 * (dudx ** 2 + dvdy ** 2 + dwdz ** 2) + (dudy + dvdx) ** 2
        delta = (self.dz * np.float32(c.dx * c.dy)) ** np.float32(1.0 / 3.0)
        km = (np.float32(c.smagorinsky) * delta[:, None, None]) ** 2 * cp.sqrt(s2)
        if c.viscosity > 0.0:
            km = cp.full(th.shape, np.float32(c.viscosity), cp.float32)
        kh = km / np.float32(c.prandtl)

        diffuse = lambda phi, k: self._diffuse(cp, phi, k)
        self._kh = kh
        tth += diffuse(th, kh)
        self._surface(cp, tth)
        tu += diffuse(u, half * (km + cp.roll(km, 1, 2)))
        tv += diffuse(v, half * (km + cp.roll(km, 1, 1)))
        if c.drag_coefficient:
            self._drag(cp, s, tu, tv)
        if self.wall is not None:
            self._wall_stress(cp, s, tu, tv, tw)
        # w: horizontal and vertical down-gradient mixing on the levels
        kw = cp.zeros_like(w)
        kw[1:-1] = half * (km[1:] + km[:-1])
        kxw = half * (kw + cp.roll(kw, 1, 2))
        kyw = half * (kw + cp.roll(kw, 1, 1))
        fx = kxw * (w - cp.roll(w, 1, 2)) / dx
        fy = kyw * (w - cp.roll(w, 1, 1)) / dy
        hw = (cp.roll(fx, -1, 2) - fx) / dx + (cp.roll(fy, -1, 1) - fy) / dy
        fzm = rho * km * (w[1:] - w[:-1]) / dz
        tw[1:-1] += hw[1:-1] + (fzm[1:] - fzm[:-1]) / (dzw[1:-1] * rhow[1:-1])

    # ---- the step --------------------------------------------------------------
    def step(self, s: AnelasticState, n: int = 1) -> AnelasticState:
        """``n`` RK3 steps, a projection after every stage."""
        dt = float(self.cfg.dt)
        for _ in range(n):
            u0, v0, w0, t0 = s.u.copy(), s.v.copy(), s.w.copy(), s.theta.copy()
            q0 = None if s.tracer is None else s.tracer.copy()
            for frac in (1.0 / 3.0, 0.5, 1.0):
                self._kh = None
                tu, tv, tw, tth = self.tendencies(s)
                tq = None if s.tracer is None else self.tracer_tendencies(s)
                h = np.float32(frac * dt)
                s.u = u0 + h * tu
                s.v = v0 + h * tv
                s.w = w0 + h * tw
                s.theta = t0 + h * tth
                if tq is not None:
                    s.tracer = q0 + h * tq
                s.w[0] = 0.0
                s.w[-1] = 0.0
                s.pi = self.projection.project(s.u, s.v, s.w, frac * dt)
            s.time += dt
            s.steps += 1
        return s

    # ---- checkpoints ------------------------------------------------------------
    CHECKPOINT_FIELDS = ("u", "v", "w", "theta", "pi", "tracer")

    def checkpoint(self, s: AnelasticState) -> dict:
        """The state's words and clock, with the settings it ran under."""
        import dataclasses

        import cupy as cp
        out = {name: cp.asnumpy(getattr(s, name)) for name in self.CHECKPOINT_FIELDS
               if getattr(s, name) is not None}
        out.update(time=np.float64(s.time), steps=np.int64(s.steps),
                   config=np.asarray(repr(dataclasses.asdict(self.cfg))),
                   solid=np.asarray(self.solid_sha256))
        return out

    def restore(self, saved: dict) -> AnelasticState:
        """A state from :meth:`checkpoint`; other settings refuse by name."""
        import dataclasses

        import cupy as cp
        if str(np.asarray(saved["config"])) != repr(dataclasses.asdict(self.cfg)):
            raise AnelasticRefused("the checkpoint was written under other anelastic "
                                   "settings; a resume continues the run it was written by")
        if str(np.asarray(saved.get("solid", ""))) != self.solid_sha256:
            raise AnelasticRefused("the checkpoint was written with other obstacles "
                                   "(another solid mask)")
        s = self.zeros()
        for name in self.CHECKPOINT_FIELDS:
            if getattr(s, name) is None:
                continue
            value = np.asarray(saved[name])
            if value.shape != getattr(s, name).shape or value.dtype != np.float32:
                raise AnelasticRefused(f"checkpoint field {name!r} is {value.dtype}{value.shape}")
            setattr(s, name, cp.asarray(value))
        s.time = float(saved["time"])
        s.steps = int(saved["steps"])
        return s

    def save(self, path, s: AnelasticState) -> None:
        np.savez(path, **self.checkpoint(s))

    def load(self, path) -> AnelasticState:
        with np.load(path) as saved:
            return self.restore({k: saved[k] for k in saved.files})

    def divergence(self, s: AnelasticState):
        div = self.poisson.divergence(s.u, s.v, s.w)
        if self.solid is not None:
            import cupy as cp
            div = cp.where(self.solid, 0.0, div)
        return div

    def theta_content(self, s: AnelasticState) -> float:
        """sum(rho0 theta' dV) (kg K), float64 on the host."""
        import cupy as cp
        c = self.cfg
        vol = cp.asnumpy(self.rho * self.dz).astype(np.float64) * c.dx * c.dy
        return float((cp.asnumpy(s.theta).astype(np.float64).sum(axis=(1, 2)) * vol).sum())


__all__ = ["AnelasticConfig", "AnelasticLeaf", "AnelasticRefused", "AnelasticState",
           "base_state"]
