"""Sixth-order horizontal diffusion TL/AD (``diff_6th_opt`` 1 and 2): WRF
4.8.1's sixth_order_diffusion (dyn_em/module_big_step_utilities_em.F:6220-
6636) and WRFPLUS 4.8.1's G_ and A_SIXTH_ORDER_DIFFUSION
(wrftladj/module_big_step_utilities_em_tl.F:6968-7208, _ad.F:14400-14804;
the three routines are word-identical in WRF/WRFPLUS 4.7.1).

One row adds to a held tendency, on every point (k, j, i) of its range,

    tendency += coef msf_x (sd1 mu1 D_x1 - sd0 mu0 D_x0)
              + coef msf_y (sd1 mu1 D_y1 - sd0 mu0 D_y0),

with ``coef = diff_6th_factor 0.015625 / (2 dt)``, the face differences
``D_x0 = 10 (f_i - f_i-1) - 5 (f_i+1 - f_i-2) + (f_i+2 - f_i-3)`` and
``D_x1`` the same one face on, each zeroed under ``diff_6th_opt = 2``
where ``D (f across the face) <= 0`` (the base state's branch: the TL
and AD zero the tangent there too), ``mu0`` / ``mu1`` the faces' column
mass (the stagger's average of ``c1 mut + c2``) and ``sd0`` / ``sd1``
the slope damping of ``diff_6th_slopeopt`` (``max(1 - dz/dzthresh, 0)``
from the base geopotential phb, passive).

Two forms (:attr:`SixthGeometry.form`):

- ``"wrf"`` (the default): the tangent of WRF 4.8.1's routine, the
  forward model woof's strict primal runs (dycore.launch_diff6): hybrid
  ``c1``/``c2`` (c1h/c2h; c1f/c2f for w), the map factors (msfu, msfv,
  msft: woof's conformal grids carry one per stagger, WRF's x and y
  factors) and the slope damping;
- ``"wrfplus"``: WRFPLUS's TL arithmetic, generated from WRF 3.x's routine
  and never updated: the column mass ``mut`` alone (no c1/c2, equal to the
  NL only at hybrid_opt 0), no map factor and no slope damping.

Both run the range WRF 4.8.1's routine takes on a specified (or nested)
domain (i from ids+3, to ide-3 for u and ide-4 otherwise; j likewise):
in woof's 0-based indices points 3 .. n-4 of the field's own extent on
both axes, every level (w from the second).  WRFPLUS's TL runs its..ite
(it declares ``specified`` and never sets it), reading the memory halo
next to the boundary; the oracle fixtures compare the interior both forms
share.  Periodic axes are not covered (the step binding refuses them).

Same conventions as :mod:`woof.grad.wrfplus.pdadv`: ``s6_tl(state,
pert_state, traj, pert, geom, nl=...)`` adds into ``state["tend"]`` (and
the tangent into ``pert_state["tend"]``); ``s6_ad(adj_state, traj, adj,
geom)`` adds into ``adj`` (``field``, ``mut``) and leaves the tendency's
adjoint unchanged.  ``traj``: :data:`S6_ACTIVE` and :data:`S6_PASSIVE`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

S6_STATE = ("tend",)
S6_ACTIVE = ("field", "mut")
S6_PASSIVE = ("c1", "c2", "msfu", "msfv", "msft", "phb")
STAGGERS = ("u", "v", "w", "m")
FORMS = ("wrf", "wrfplus")

#: The face-difference stencils: (offset, weight) of D_0 and D_1.
_D0 = ((0, 10.0), (-1, -10.0), (1, -5.0), (-2, 5.0), (2, 1.0), (-3, -1.0))
_D1 = ((1, 10.0), (0, -10.0), (2, -5.0), (-1, 5.0), (3, 1.0), (-2, -1.0))
_Q = 0.25
#: Each stagger's face mass, (weight, dj, di) terms on the mass grid at
#: the point's own (j, i), per axis and side (WRF's mu_avg_p0 / _p1).
_MASS = {
    ("u", 0): (((1.0, 0, -1),), ((1.0, 0, 0),)),
    ("v", 0): (((_Q, -1, -1), (_Q, -1, 0), (_Q, 0, -1), (_Q, 0, 0)),
               ((_Q, -1, 0), (_Q, -1, 1), (_Q, 0, 0), (_Q, 0, 1))),
    ("m", 0): (((0.5, 0, -1), (0.5, 0, 0)), ((0.5, 0, 0), (0.5, 0, 1))),
    ("u", 1): (((_Q, -1, -1), (_Q, -1, 0), (_Q, 0, -1), (_Q, 0, 0)),
               ((_Q, 0, -1), (_Q, 0, 0), (_Q, 1, -1), (_Q, 1, 0))),
    ("v", 1): (((1.0, -1, 0),), ((1.0, 0, 0),)),
    ("m", 1): (((0.5, -1, 0), (0.5, 0, 0)), ((0.5, 0, 0), (0.5, 1, 0))),
}
#: The map factor each stagger's row takes (msfux / msfvx / msftx and the
#: y factors, one array per stagger on woof's grids).
_MSF = {"u": "msfu", "v": "msfv", "w": "msft", "m": "msft"}


@dataclass(frozen=True)
class SixthGeometry:
    """One row: the grid (mass points), the field's ``stagger`` (u, v, w
    or m), ``opt`` (diff_6th_opt 1 or 2), ``coef`` (diff_6th_factor
    0.015625 / (2 dt), with the row's dt: the step's for u, v, w and
    theta, dt_rk for a scalar), the ``form`` and, form "wrf" only,
    ``slope`` (diff_6th_slopeopt >= 1) with ``thresh`` (diff_6th_thresh)
    and the spacings."""
    nz: int
    ny: int
    nx: int
    stagger: str
    opt: int
    coef: float
    form: str = "wrf"
    slope: int = 0
    thresh: float = 0.0
    dx: float = 0.0
    dy: float = 0.0

    def __post_init__(self):
        if self.stagger not in STAGGERS:
            raise ValueError(f"stagger is one of {STAGGERS}, got {self.stagger!r}")
        if self.opt not in (1, 2):
            raise ValueError(f"diff_6th_opt is 1 or 2, got {self.opt}")
        if self.form not in FORMS:
            raise ValueError(f"form is one of {FORMS}, got {self.form!r}")
        if self.slope and self.form != "wrf":
            raise ValueError("the slope damping belongs to the wrf form (WRFPLUS's TL has none)")
        if self.slope and not (self.thresh > 0 and self.dx > 0 and self.dy > 0):
            raise ValueError("the slope damping needs diff_6th_thresh, dx and dy > 0")

    def validate(self) -> None:
        if min(self.ny, self.nx) < 8:
            raise ValueError(f"the sixth-order rows need ny, nx >= 8 (three points each "
                             f"side of a range of at least one), got {self.ny} x {self.nx}")
        if self.stagger == "w" and self.nz < 2:
            raise ValueError("the w row needs nz >= 2")


def s6_shapes(geom: SixthGeometry) -> dict:
    nz, ny, nx = geom.nz, geom.ny, geom.nx
    field = {"u": (nz, ny, nx + 1), "v": (nz, ny + 1, nx), "w": (nz + 1, ny, nx),
             "m": (nz, ny, nx)}[geom.stagger]
    lev = nz + 1 if geom.stagger == "w" else nz
    return {"tend": field, "field": field, "mut": (ny, nx), "c1": (lev,), "c2": (lev,),
            "msfu": (ny, nx + 1), "msfv": (ny + 1, nx), "msft": (ny, nx),
            "phb": (nz + 1, ny, nx)}


def _ranges(geom):
    """The levels and the point rows/columns (slices of the field)."""
    K, J, I = s6_shapes(geom)["field"]
    ks = slice(1, geom.nz) if geom.stagger == "w" else slice(0, geom.nz)
    return ks, slice(3, J - 3), slice(3, I - 3)


def _sh(s, d):
    return slice(s.start + d, s.stop + d)


def _at(a, ks, sj, si, axis, d):
    """``a`` at the points shifted ``d`` along ``axis`` (0 x, 1 y)."""
    return a[ks, sj, _sh(si, d)] if axis == 0 else a[ks, _sh(sj, d), si]


def _stencil(f, ks, sj, si, axis, taps):
    out = None
    for d, w in taps:
        t = w * _at(f, ks, sj, si, axis, d)
        out = t if out is None else out + t
    return out


def _mass_terms(geom, axis):
    return _MASS[("m" if geom.stagger == "w" else geom.stagger, axis)]


def _avg(M, sj, si, terms):
    out = None
    for w, dj, di in terms:
        t = w * M[:, _sh(sj, dj), _sh(si, di)]
        out = t if out is None else out + t
    return out


def _absf(xp, a):
    return xp.where(a < 0, -a, a)


def _maxf(xp, a, b):
    return xp.where(a > b, a, b)


def _slope(xp, geom, tr, ks, sj, si, axis):
    """(sd0, sd1) of ``axis`` (WRF's slopedamp_p0 / _p1), or (1, 1)."""
    if not geom.slope:
        return 1.0, 1.0
    phb, msfu, msfv = tr["phb"], tr["msfu"], tr["msfv"]

    def P(dj, di):
        return phb[ks, _sh(sj, dj), _sh(si, di)]

    def U(dj, di):
        return msfu[_sh(sj, dj), _sh(si, di)][None]

    def V(dj, di):
        return msfv[_sh(sj, dj), _sh(si, di)][None]

    s = geom.stagger
    if axis == 0:
        thresh = geom.thresh * 9.81 * geom.dx
        g = lambda dj, a, b: _absf(xp, P(dj, a) - P(dj, b)) * U(dj, a)   # noqa: E731
        if s == "u":
            z0 = _maxf(xp, g(0, 0, -1), _absf(xp, P(0, -1) - P(0, -2)) * U(0, -1))
            z1 = _maxf(xp, g(0, 1, 0), g(0, 0, -1))
        elif s == "v":
            z0 = _maxf(xp, g(0, 0, -1), g(-1, 0, -1))
            z1 = _maxf(xp, g(0, 1, 0), g(-1, 1, 0))
        else:
            z0, z1 = g(0, 0, -1), g(0, 1, 0)
    else:
        thresh = geom.thresh * 9.81 * geom.dy
        h = lambda di, a, b: _absf(xp, P(a, di) - P(b, di)) * V(a, di)   # noqa: E731
        if s == "u":
            z0 = _maxf(xp, h(0, 0, -1), h(-1, 0, -1))
            z1 = _maxf(xp, h(0, 1, 0), h(-1, 1, 0))
        elif s == "v":
            z0 = _maxf(xp, h(0, 0, -1), h(0, -1, -2))
            z1 = _maxf(xp, h(0, 1, 0), h(0, 0, -1))
        else:
            z0, z1 = h(0, 0, -1), h(0, 1, 0)
    one = 1.0
    sd0 = one - z0 / thresh
    sd1 = one - z1 / thresh
    return xp.where(sd0 > 0, sd0, 0 * sd0), xp.where(sd1 > 0, sd1, 0 * sd1)


def _paired(f, ks, sj, si, axis, side):
    """WRF's face difference in its own pairing and order (dflux_p0 / _p1,
    ``module_big_step_utilities_em.F`` sixth_order_diffusion; kernels/diff6.cu):
    the opt-2 limiter reads its sign, so an exactly zero face stays zero."""
    def a(d):
        return _at(f, ks, sj, si, axis, d + side)
    return 10.0 * (a(0) - a(-1)) - 5.0 * (a(1) - a(-2)) + (a(2) - a(-3))


def _base(xp, geom, tr):
    """The row's base pieces per axis: (fac, sd0, sd1, m0, m1, D0, D1,
    keep0, keep1) with D masked by the opt-2 limiter (keep None at opt 1)."""
    ks, sj, si = _ranges(geom)
    f = tr["field"]
    wrf = geom.form == "wrf"
    if wrf:
        c1, c2 = tr["c1"][ks][:, None, None], tr["c2"][ks][:, None, None]
        M = c1 * tr["mut"][None] + c2
        msf = tr[_MSF[geom.stagger]][sj, si][None]
    else:
        M = tr["mut"][None]
        msf = 1.0
    parts = []
    for axis in (0, 1):
        d0 = _stencil(f, ks, sj, si, axis, _D0)
        d1 = _stencil(f, ks, sj, si, axis, _D1)
        k0 = k1 = None
        if geom.opt == 2:
            p0, p1 = _paired(f, ks, sj, si, axis, 0), _paired(f, ks, sj, si, axis, 1)
            k0 = p0 * (_at(f, ks, sj, si, axis, 0) - _at(f, ks, sj, si, axis, -1)) > 0
            k1 = p1 * (_at(f, ks, sj, si, axis, 1) - _at(f, ks, sj, si, axis, 0)) > 0
            d0 = xp.where(k0, d0, 0 * d0)
            d1 = xp.where(k1, d1, 0 * d1)
        t0, t1 = _mass_terms(geom, axis)
        m0, m1 = _avg(M, sj, si, t0), _avg(M, sj, si, t1)
        sd0, sd1 = _slope(xp, geom, tr, ks, sj, si, axis) if wrf else (1.0, 1.0)
        parts.append((geom.coef * msf, sd0, sd1, m0, m1, d0, d1, k0, k1))
    return (ks, sj, si), parts


def _dmass(geom, tr, dmut, ks):
    """The tangent of c1 mut + c2 (mut's alone for the wrfplus form)."""
    if geom.form == "wrf":
        return tr["c1"][ks][:, None, None] * dmut[None]
    return dmut[None]


def s6_tl(state, pert_state, traj, pert, geom: SixthGeometry, *, nl: bool = True) -> None:
    """Add the row into ``state["tend"]`` (when ``nl``) and its tangent
    in ``pert`` (field, mut) into ``pert_state["tend"]``."""
    import cupy as cp
    from ._mode import base_only_active
    (ks, sj, si), parts = _base(cp, geom, traj)
    tl = pert_state is not None and not base_only_active()
    if tl:
        dM = _dmass(geom, traj, pert["mut"], ks)
        dt_ = None
    nlv = None
    for axis, (fac, sd0, sd1, m0, m1, d0, d1, k0, k1) in enumerate(parts):
        v = fac * ((sd1 * m1) * d1 - (sd0 * m0) * d0)
        nlv = v if nlv is None else nlv + v
        if tl:
            g0 = _stencil(pert["field"], ks, sj, si, axis, _D0)
            g1 = _stencil(pert["field"], ks, sj, si, axis, _D1)
            if k0 is not None:
                g0 = cp.where(k0, g0, 0 * g0)
                g1 = cp.where(k1, g1, 0 * g1)
            t0, t1 = _mass_terms(geom, axis)
            dm0, dm1 = _avg(dM, sj, si, t0), _avg(dM, sj, si, t1)
            w = fac * (sd1 * (m1 * g1 + dm1 * d1) - sd0 * (m0 * g0 + dm0 * d0))
            dt_ = w if dt_ is None else dt_ + w
    if tl:
        pert_state["tend"][ks, sj, si] += dt_
    if nl:
        state["tend"][ks, sj, si] += nlv


def s6_ad(adj_state, traj, adj, geom: SixthGeometry) -> None:
    """Adjoint of :func:`s6_tl`: add into ``adj`` (field, mut) from
    ``adj_state["tend"]`` (unchanged: the row adds)."""
    import cupy as cp
    (ks, sj, si), parts = _base(cp, geom, traj)
    a = adj_state["tend"][ks, sj, si]
    af = adj["field"]
    aM = None
    for axis, (fac, sd0, sd1, m0, m1, d0, d1, k0, k1) in enumerate(parts):
        ax = fac * a
        a1, a0 = ax * sd1, -(ax * sd0)
        g1, g0 = a1 * m1, a0 * m0
        if k0 is not None:
            g0 = cp.where(k0, g0, 0 * g0)
            g1 = cp.where(k1, g1, 0 * g1)
        for taps, g in ((_D0, g0), (_D1, g1)):
            for d, w in taps:
                if axis == 0:
                    af[ks, sj, _sh(si, d)] += w * g
                else:
                    af[ks, _sh(sj, d), si] += w * g
        if aM is None:
            aM = cp.zeros((ks.stop - ks.start,) + tuple(traj["mut"].shape), dtype=a.dtype)
        t0, t1 = _mass_terms(geom, axis)
        for terms, am in ((t0, a0 * d0), (t1, a1 * d1)):
            for w, dj, di in terms:
                aM[:, _sh(sj, dj), _sh(si, di)] += w * am
    if geom.form == "wrf":
        adj["mut"] += (traj["c1"][ks][:, None, None] * aM).sum(axis=0)
    else:
        adj["mut"] += aM.sum(axis=0)
