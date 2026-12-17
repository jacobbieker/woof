"""Modified Kessler warm rain TL/AD (mp_physics = 99, WRFPLUS's
MKESSLERSCHEME; 4D-Var L0, WRFDA's da_tl_model physics): WRFPLUS 4.7.1
wrftladj/module_mp_mkessler.F (MKESSLER), _tl.F (G_MKESSLER) and _ad.F
(A_MKESSLER), as the microphysics driver calls them (T = th_phy, P =
p_phy, RHO, PII = pi_phy, Z, DZ8W, DT_IN = the step's dt).

Per column, in order:

- SMALLSTEP (base only): the rain fall speed ``vt = 36.34 qrr**0.1364
  sqrt(rho(1)/rho)`` below the top, its largest Courant number ``crmax``
  and ``nfall = NINT(0.5 + crmax/0.75)`` sedimentation substeps;
- RFALL_D, ``nfall`` times with ``dtfall = dt/nfall``: clip, fall speed
  (and its TL), the surface rain ``rainncv0 = 1000 rho(1) qr(1) vt(1)
  dtfall/rhowater`` summed into ``rainncv``, the flux update of ``qr``
  from the substep's old values, clip;
- AUTOCA_D: autoconversion and accretion (``qrprod``);
- SATADJ_D: saturation adjustment with rain evaporation, the latent
  heat into ``th``.

Every branch follows the base state, as G_/A_MKESSLER do (``where``
masks on the tape, :mod:`woof.grad.wrfplus._lintape`).  ``z`` and
``dz8w`` are passive (WRFPLUS gives them no TL).  Two of the routine's
words are kept as they are (finding notes in the module text below):
``rdzk`` is the last column's for every column, and AUTOCA's
no-cloud-left branch moves no rain.

Same conventions as :mod:`woof.grad.wrfplus.pdadv`: ``mk_tl(state,
pert_state, traj, pert, geom, nl=...)``; ``mk_ad(adj_state, traj, adj,
geom)`` adding into ``adj``.  ``traj`` holds the base before the call
(:data:`MK_STATE` and :data:`MK_ACTIVE`, :data:`MK_PASSIVE`).  Only the
driver's columns change (a specified domain's ring of ``spec_zone`` is
left as it is); ``rainncv`` is this step's, overwritten there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from woof.core.constants import CP, EP2, RHOWATER, SVP1, SVP2, SVP3, SVPT0, XLV

from . import _fused
from ._lintape import Tape
from ._mode import base_only_active

MK_STATE = ("th", "qv", "qc", "qr", "rainncv")
MK_ACTIVE = ("th", "qv", "qc", "qr", "p", "rho", "pii")
MK_PASSIVE = ("z", "dz8w")
#: the species and theta, in and out (rainncv is out only)
MK_INOUT = ("th", "qv", "qc", "qr")

C1, C2, C3, C4 = 0.001, 0.001, 2.2, 0.875
MAX_CR = 0.75
QRRC = 1.0e-5


@dataclass(frozen=True)
class MKGeometry:
    """The grid (mass points, ``nz`` levels: WRF's kte), the step's
    ``dt``, the driver's columns (``spec_zone`` rows and columns off each
    edge of a specified domain, 0 otherwise) and the constants the driver
    passes (WRF's module_model_constants values by default)."""
    nz: int
    ny: int
    nx: int
    dt: float
    spec_zone: int = 0
    xlv: float = XLV
    cp: float = CP
    ep2: float = EP2
    svp1: float = SVP1
    svp2: float = SVP2
    svp3: float = SVP3
    svpt0: float = SVPT0
    rhowater: float = RHOWATER

    def validate(self) -> None:
        if self.nz < 2:
            raise ValueError(f"nz must be >= 2 (rdzk reads two levels), got {self.nz}")
        if not 0 <= 2 * self.spec_zone < min(self.ny, self.nx):
            raise ValueError(f"spec_zone {self.spec_zone} leaves no columns in "
                             f"{self.ny}x{self.nx}")
        if not self.dt > 0:
            raise ValueError(f"dt must be > 0, got {self.dt!r}")

    @property
    def cols(self) -> tuple:
        sz = self.spec_zone
        return (slice(None), slice(sz, self.ny - sz), slice(sz, self.nx - sz))


def mk_shapes(geom: MKGeometry) -> dict:
    m = (geom.nz, geom.ny, geom.nx)
    return {"th": m, "qv": m, "qc": m, "qr": m, "p": m, "rho": m, "pii": m,
            "z": m, "dz8w": m, "rainncv": (geom.ny, geom.nx)}


def _prepare(geom, named) -> np.dtype:
    geom.validate()
    shapes = mk_shapes(geom)
    kinds = set()
    for label, name, a in named:
        if tuple(a.shape) != shapes[name]:
            raise ValueError(f"{label} {name}: shape {tuple(a.shape)}, expected {shapes[name]}")
        kinds.add(np.dtype(a.dtype))
    if len(kinds) != 1 or kinds & {np.dtype(np.float64), np.dtype(np.float32)} != kinds:
        raise TypeError(f"mkessler runs in one of float64/float32, got {sorted(map(str, kinds))}")
    return kinds.pop()


# ------------------------------------------------------------ the routine

def _clip(T, xp, x, xd):
    """``IF (x .LT. 0) x = 0`` and its TL (``xd = 0`` there)."""
    neg = x < 0
    y = xp.where(neg, xp.zeros_like(x), x)
    if not T.on:
        return y, None
    return y, T.lin(((~neg).astype(x.dtype), xd))


def _fall_speed(T, xp, q, qd, rho, rhod, rho1, rho1d):
    """``vt`` (and ``vtd``): RFALL_D's first loop over every level."""
    qrr = q * 0.001 * rho
    arg1 = rho1 / rho
    vtden = xp.sqrt(arg1)
    sel = qrr / (0.001 * rho) >= 1e-5
    qs = xp.where(sel, qrr, xp.ones_like(qrr))
    zero = xp.zeros_like(qrr)
    vt = xp.where(sel, 36.34 * qs ** 0.1364 * vtden, zero)
    if not T.on:
        return vt, None
    a = xp.where(sel, 36.34 * (0.1364 * qs ** (-0.8636)) * vtden, zero)   # d vt / d qrr
    b = xp.where(sel, 36.34 * qs ** 0.1364, zero)                          # d vt / d vtden
    hv = b / (2.0 * vtden)                                                 # d vt / d arg1
    vtd = T.lin((a * (0.001 * rho), qd),
                (a * (0.001 * q) - hv * rho1 / (rho * rho), rhod),
                (hv / rho, rho1d))
    return vt, vtd


def _rfall(T, xp, q, qd, rho, rhod, rdzk, dtfall, rhowat):
    """One RFALL_D substep over every column: ``(q, qd, rainncv0,
    rainncv0d)``."""
    q, qd = _clip(T, xp, q, qd)
    rho1 = rho[0:1]
    rho1d = T.pick(rhod, slice(0, 1))
    vt, vtd = _fall_speed(T, xp, q, qd, rho, rhod, rho1, rho1d)
    fac_lo = dtfall * rdzk[:-1] / rho[:-1]
    fac_top = dtfall * rdzk[-1:]
    ppt = rho1 * q[0:1] * vt[0:1] * dtfall / rhowat
    rain = (ppt * 1000.0)[0]
    flux = rho * q * vt
    lo = q[:-1] - fac_lo * (flux[:-1] - flux[1:])
    top = q[-1:] - fac_top * q[-1:] * vt[-1:]
    qn = xp.concatenate([lo, top], axis=0)
    raind = qnd = None
    if T.on:
        q1d, vt1d = T.pick(qd, slice(0, 1)), T.pick(vtd, slice(0, 1))
        c = 1000.0 * dtfall / rhowat
        raind = T.pick(T.lin((c * q[0:1] * vt[0:1], rho1d), (c * rho1 * vt[0:1], q1d),
                             (c * rho1 * q[0:1], vt1d)), 0)
        fluxd = T.lin((q * vt, rhod), (rho * vt, qd), (rho * q, vtd))
        dflux = T.lin((1.0, T.pick(fluxd, slice(0, -1))), (-1.0, T.pick(fluxd, slice(1, None))))
        facd = T.lin((-(dtfall * rdzk[:-1]) / (rho[:-1] * rho[:-1]), T.pick(rhod, slice(0, -1))))
        lod = T.lin((1.0, T.pick(qd, slice(0, -1))), (-(flux[:-1] - flux[1:]), facd),
                    (-fac_lo, dflux))
        topd = T.lin((1.0 - fac_top * vt[-1:], T.pick(qd, slice(-1, None))),
                     (-fac_top * q[-1:], T.pick(vtd, slice(-1, None))))
        qnd = T.cat([lod, topd], axis=0)
    qn, qnd = _clip(T, xp, qn, qnd)
    return qn, qnd, rain, raind


def _smallstep(xp, qr, rho, rdzw, dt):
    """SMALLSTEP: each column's ``nfall`` (base only, before any clip)."""
    q, r = qr[:-1], rho[:-1]
    qrr = q * 0.001 * r
    vtden = xp.sqrt(rho[0:1] / r)
    sel = qrr / (0.001 * r) >= 1e-5
    qs = xp.where(sel, qrr, xp.ones_like(qrr))
    vt = xp.where(sel, 36.34 * qs ** 0.1364 * vtden, xp.zeros_like(qrr))
    crmax = xp.maximum((vt * dt * rdzw[:-1]).max(axis=0), 0.0)
    return xp.floor(0.5 + crmax / MAX_CR + 0.5)         # NINT of a positive value


def _autoca(T, xp, qc, qcd, qr, qrd, dt):
    qr, qrd = _clip(T, xp, qr, qrd)
    qc, qcd = _clip(T, xp, qc, qcd)
    one = xp.ones_like(qr)
    zero = xp.zeros_like(qr)
    s1 = qr >= QRRC
    qrs = xp.where(s1, qr, one)
    pwr1 = qrs ** C4
    den = 1.0 + C3 * dt * pwr1
    factorn = xp.where(s1, 1.0 / den, one)
    qrprod = qc * (1.0 - factorn)
    s2 = qc - C2 > 0
    q2 = factorn * C1 * dt * (qc - C2)
    cap = s2 & (q2 > qc - C2)
    qrprod2 = xp.where(cap, qc - C2, xp.where(s2, q2, zero))
    qrprod = qrprod + qrprod2
    s3 = qc - qrprod > 0
    qc_new = xp.where(s3, qc - qrprod, zero)
    qr_new = xp.where(s3, qr + qrprod, qr)     # else: qrprod = the zeroed qc
    if not T.on:
        return qc_new, None, qr_new, None
    dfac = xp.where(s1, -(C3 * dt * (C4 * qrs ** (C4 - 1))) / (den * den), zero)  # d factorn / d qr
    f = s3.astype(qr.dtype)
    s2n = (s2 & ~cap).astype(qr.dtype)
    # qrprodd = qcd (1 - factorn) - qc factornd + qrprod2d
    c_qc = (1.0 - factorn) + s2n * (C1 * dt * factorn) + cap.astype(qr.dtype)
    c_qr = -qc * dfac + s2n * (C1 * dt * (qc - C2)) * dfac
    prodd = T.lin((c_qc, qcd), (c_qr, qrd))
    qcd_new = T.lin((f, qcd), (-f, prodd))
    qrd_new = T.lin((1.0, qrd), (f, prodd))
    return qc_new, qcd_new, qr_new, qrd_new


def _satadj(T, xp, qv, qvd, qc, qcd, qr, qrd, tmp, tmpd, p, pd, pii, piid, rho, rhod, dt, g):
    f5 = g.svp2 * (g.svpt0 - g.svp3) * g.xlv / g.cp
    rcgs = 0.001 * rho
    temp = pii * tmp
    tm3 = temp - g.svp3
    arg1 = g.svp2 * (temp - g.svpt0) / tm3
    es = 1000.0 * g.svp1 * xp.exp(arg1)
    pme = p - es
    qvs = g.ep2 * es / pme
    qr, qrd = _clip(T, xp, qr, qrd)
    qv, qvd = _clip(T, xp, qv, qvd)
    qc, qcd = _clip(T, xp, qc, qcd)
    dd = 1.0 + p / pme * qvs * f5 / tm3 ** 2
    qv2cl = (qv - qvs) / dd
    zero = xp.zeros_like(qv)
    one = xp.ones_like(qv)
    sub = qvs > qv
    s_r = sub & (qr >= 1e-5)
    x = xp.where(s_r, rcgs * qr, one)
    num = (1.6 + 124.9 * x ** .2046) * x ** .525
    dn = 2.55e8 / (p * qvs) + 5.4e5
    rr = (qvs - qv) / (rcgs * qvs)
    rn = xp.where(s_r, dt * (num / dn) * rr, zero)
    s_cap = sub & (rn > qr)
    rn = xp.where(s_cap, qr, rn)
    s_em = sub & (-qv2cl - qc > 0.0)
    ernmax = xp.where(s_em, -qv2cl - qc, zero)
    s_e = sub & (rn > ernmax)
    ern = xp.where(s_e, ernmax, xp.where(sub, rn, zero))
    s_p = qv2cl < -qc
    product = xp.where(s_p, -qc, qv2cl)
    qv1 = qv - product + ern
    s_v = qv1 < 0
    qv_new = xp.where(s_v, zero, qv1)
    qc_new = qc + product
    qr_new = qr - ern
    temp_new = temp + g.xlv / g.cp * (product - ern)
    tmp_new = temp_new / pii
    if not T.on:
        return qv_new, None, qc_new, None, qr_new, None, tmp_new, None
    fl = lambda m: m.astype(qv.dtype)              # noqa: E731
    tempd = T.lin((tmp, piid), (pii, tmpd))
    esd = T.lin((es * (g.svp2 * (g.svpt0 - g.svp3) / (tm3 * tm3)), tempd))
    qvsd = T.lin((g.ep2 * p / (pme * pme), esd), (-g.ep2 * es / (pme * pme), pd))
    # dd = 1 + w qvs f5 / tm3**2 with w = p/(p - es)
    wd = T.lin((-es / (pme * pme), pd), (p / (pme * pme), esd))
    ddd = T.lin((qvs * f5 / tm3 ** 2, wd), (p / pme * f5 / tm3 ** 2, qvsd),
                (-2.0 * (p / pme * qvs * f5) / tm3 ** 3, tempd))
    qv2cld = T.lin((1.0 / dd, qvd), (-1.0 / dd, qvsd), (-(qv - qvs) / (dd * dd), ddd))
    # rn2qv = dt (num/dn) rr
    xd = T.lin((0.001 * qr, rhod), (rcgs, qrd))
    dnum = (124.9 * .2046 * x ** (-0.7954)) * x ** .525 + \
        (1.6 + 124.9 * x ** .2046) * (.525 * x ** (-0.475))
    numd = T.lin((dnum, xd))
    dnd = T.lin((-2.55e8 / (p * qvs) ** 2 * qvs, pd), (-2.55e8 / (p * qvs) ** 2 * p, qvsd))
    rcq = rcgs * qvs
    rrd = T.lin((1.0 / rcq, qvsd), (-1.0 / rcq, qvd),
                (-(qvs - qv) / (rcq * rcq) * qvs * 0.001, rhod),
                (-(qvs - qv) / (rcq * rcq) * rcgs, qvsd))
    sr = fl(s_r & ~s_cap)
    rnd = T.lin((sr * dt * rr / dn, numd), (-sr * dt * rr * num / (dn * dn), dnd),
                (sr * dt * num / dn, rrd), (fl(s_cap), qrd))
    ernmaxd = T.lin((-fl(s_em), qv2cld), (-fl(s_em), qcd))
    se = fl(s_e)
    ernd = T.lin((se, ernmaxd), (fl(sub & ~s_e), rnd))
    sp = fl(s_p)
    productd = T.lin((-sp, qcd), (1.0 - sp, qv2cld))
    keep = fl(~s_v)
    qvd_new = T.lin((keep, qvd), (-keep, productd), (keep, ernd))
    qcd_new = T.lin((1.0, qcd), (1.0, productd))
    qrd_new = T.lin((1.0, qrd), (-1.0, ernd))
    tempd_new = T.lin((1.0, tempd), (g.xlv / g.cp, productd), (-g.xlv / g.cp, ernd))
    tmpd_new = T.lin((1.0 / pii, tempd_new), (-temp_new / (pii * pii), piid))
    return qv_new, qvd_new, qc_new, qcd_new, qr_new, qrd_new, tmp_new, tmpd_new


def nfall_max(xp, b, geom: MKGeometry) -> int:
    """The largest ``nfall`` over the columns ``b`` (a host read), as
    :func:`_record` computes it."""
    return int(_smallstep(xp, b["qr"], b["rho"], 1.0 / b["dz8w"], geom.dt).max())


def _record(T, xp, b, geom: MKGeometry, d=None, nmax=None):
    """The routine on the driver's columns ``b`` (base arrays), recording
    on ``T``: returns the outputs (base) and their tape variables.  ``d``
    holds the inputs' variables when a composite records the routine
    (:mod:`woof.grad.wrfplus.physics`); new tape inputs otherwise.
    ``nmax``: :func:`nfall_max` of ``b`` when the caller has it (a graph
    capture cannot read the card); read here otherwise.  The fused route
    (:mod:`._fused`) runs the kernels instead and needs no ``nmax``."""
    if _fused.active(xp):
        return _fused_record(T, xp, b, geom, d)
    if d is None:
        d = {n: T.input(b[n].shape) for n in MK_ACTIVE}
    z = b["z"]
    # rdzk is filled per column in a loop of its own ahead of the column
    # loop (module_mp_mkessler.F:62-68, _tl.F:72-79): every column falls
    # with the last one's (ite, jte) 1/dz.
    zl = z[:, -1, -1]
    rdzk = xp.concatenate([1.0 / (zl[1:] - zl[:-1]), 1.0 / (zl[-1:] - zl[-2:-1])])
    rdzk = rdzk[:, None, None]
    rdzw = 1.0 / b["dz8w"]
    dt = geom.dt
    nfall = _smallstep(xp, b["qr"], b["rho"], rdzw, dt)
    dtfall = (dt / nfall)[None]
    q, qd = b["qr"], d["qr"]
    rain = xp.zeros_like(b["qr"][0])
    raind = T.lin(shape=rain.shape) if T.on else None
    if nmax is None:
        nmax = int(nfall.max())
    for n in range(1, nmax + 1):
        on = nfall >= n
        qn, qnd, r0, r0d = _rfall(T, xp, q, qd, b["rho"], d["rho"], rdzk, dtfall, geom.rhowater)
        q = xp.where(on[None], qn, q)
        rain = rain + xp.where(on, r0, xp.zeros_like(r0))
        if T.on:
            f = on.astype(q.dtype)
            qd = T.lin((f[None], qnd), ((1.0 - f)[None], qd))
            raind = T.lin((1.0, raind), (f, r0d))
    qc, qcd, q, qd = _autoca(T, xp, b["qc"], d["qc"], q, qd, dt)
    qv, qvd, qc, qcd, q, qd, th, thd = _satadj(
        T, xp, b["qv"], d["qv"], qc, qcd, q, qd, b["th"], d["th"], b["p"], d["p"],
        b["pii"], d["pii"], b["rho"], d["rho"], dt, geom)
    out = {"th": th, "qv": qv, "qc": qc, "qr": q, "rainncv": rain}
    outd = {"th": thd, "qv": qvd, "qc": qcd, "qr": qd, "rainncv": raind}
    return d, out, outd


#: the fused kernels' level bound (their per-thread arrays are sized at
#: compile time: nz rounded up to a multiple of 16, at most this)
FUSED_NZ_LIMIT = 256
_FUSED_THREADS = 64


def _fused_rdzk(xp, z):
    zl = z[:, -1, -1]
    return xp.ascontiguousarray(
        xp.concatenate([1.0 / (zl[1:] - zl[:-1]), 1.0 / (zl[-1:] - zl[-2:-1])]))


def _fused_record(T, xp, b, geom: MKGeometry, d=None):
    """:func:`_record` by the fused kernels (kernels/mkessler.cu): the base
    outputs from ``mk_fwd`` now and, when ``T.on``, one custom statement
    whose TL launches ``mk_fwd`` with the tangents and whose adjoint
    launches ``mk_ad``.  Each thread loops its own column's ``nfall``
    substeps, so nothing is read from the card."""
    from .acoustic import _kernel
    if d is None:
        d = {n: T.input(b[n].shape) for n in MK_ACTIVE}
    shape = tuple(int(s) for s in b["qr"].shape)
    nz, cs = shape[0], shape[1:]
    ncol = int(np.prod(cs))
    if nz > FUSED_NZ_LIMIT:
        raise ValueError(f"the fused modified Kessler takes nz <= {FUSED_NZ_LIMIT}, got {nz} "
                         "(WOOF_WRFPLUS_FUSED_PHYSICS=0 takes the tape route)")
    dtype = np.dtype(b["qr"].dtype)
    defines = (("MK_NZMAX", -(-nz // 16) * 16),)
    base = tuple(xp.ascontiguousarray(b[n]) for n in MK_ACTIVE + ("dz8w",))
    base += (_fused_rdzk(xp, b["z"]),)
    g = geom
    consts = tuple(np.float64(v) for v in (g.dt, g.rhowater, g.xlv, g.cp, g.ep2, g.svp1,
                                           g.svp2, g.svp3, g.svpt0))
    grid, block = ((ncol + _FUSED_THREADS - 1) // _FUSED_THREADS,), (_FUSED_THREADS,)
    fwd = _kernel("mkessler", "mk_fwd", dtype, defines)
    dummy = xp.empty(1, dtype=dtype)

    def new():
        return [xp.empty(shape, dtype=dtype) for _ in MK_INOUT] + [xp.empty(cs, dtype=dtype)]

    def launch(tang, outs, outd, nl, tl):
        fwd(grid, block, base + tang + tuple(outs) + tuple(outd)
            + (np.int32(nz), np.int32(ncol), np.int32(nl), np.int32(tl)) + consts)

    outs = new()
    launch((dummy,) * len(MK_ACTIVE), outs, (dummy,) * 5, 1, 0)
    names = MK_INOUT + ("rainncv",)
    out = dict(zip(names, outs))
    if not T.on:
        return d, out, dict.fromkeys(names)

    def tl(dxs):
        outd = new()
        launch(tuple(xp.ascontiguousarray(a) for a in dxs), (dummy,) * 5, outd, 0, 1)
        return outd

    def ad(gs):
        sh = [shape] * len(MK_INOUT) + [cs]
        gs = tuple(xp.zeros(s, dtype=dtype) if a is None else xp.ascontiguousarray(a)
                   for a, s in zip(gs, sh))
        ins = [xp.empty(shape, dtype=dtype) for _ in MK_ACTIVE]
        _kernel("mkessler", "mk_ad", dtype, defines)(
            grid, block, base + gs + tuple(ins) + (np.int32(nz), np.int32(ncol)) + consts)
        return ins

    outd = T.custom([d[n] for n in MK_ACTIVE], [shape] * len(MK_INOUT) + [cs], tl, ad)
    return d, out, dict(zip(names, outd))


def _cols(traj, geom):
    c = geom.cols
    return {n: traj[n][c] for n in MK_ACTIVE + MK_PASSIVE}


def mk_tl(state, pert_state, traj, pert, geom: MKGeometry, *, nl=True) -> None:
    """TL of MKESSLER: ``state`` (:data:`MK_STATE`) when ``nl``,
    ``pert_state`` from the perturbations of :data:`MK_ACTIVE` in
    ``pert`` (which may hold ``pert_state``'s own arrays: they are read
    before they are written)."""
    import cupy as cp
    tl = not base_only_active()
    names = [("traj", n, traj[n]) for n in MK_ACTIVE + MK_PASSIVE]
    names += [("state", n, state[n]) for n in MK_STATE]
    if tl:
        names += [("pert", n, pert[n]) for n in MK_ACTIVE]
        names += [("pert", n, pert_state[n]) for n in MK_STATE]
    dtype = _prepare(geom, names)
    T = Tape(cp, dtype, on=tl)
    d, out, outd = _record(T, cp, _cols(traj, geom), geom)
    c = geom.cols
    if tl:
        r = T.tl({d[n]: pert[n][c].copy() for n in MK_ACTIVE})
        for n in MK_STATE:
            pert_state[n][c[1:] if n == "rainncv" else c] = r[outd[n]]
    if nl:
        for n in MK_STATE:
            state[n][c[1:] if n == "rainncv" else c] = out[n]


def mk_ad(adj_state, traj, adj, geom: MKGeometry) -> None:
    """Adjoint of :func:`mk_tl`: ``adj_state`` (:data:`MK_STATE`, zeroed on
    the driver's columns: the routine overwrites them) into ``adj``
    (:data:`MK_ACTIVE`; ``adj['qv']`` may be ``adj_state['qv']``)."""
    import cupy as cp
    names = [("traj", n, traj[n]) for n in MK_ACTIVE + MK_PASSIVE]
    names += [("adj", n, adj_state[n]) for n in MK_STATE]
    names += [("adj", n, adj[n]) for n in MK_ACTIVE]
    dtype = _prepare(geom, names)
    T = Tape(cp, dtype, on=True)
    d, _, outd = _record(T, cp, _cols(traj, geom), geom)
    c = geom.cols
    cot = {}
    for n in MK_STATE:
        k = c[1:] if n == "rainncv" else c
        cot[outd[n]] = adj_state[n][k].copy()
        adj_state[n][k] = 0
    ins = T.ad(cot)
    for n in MK_ACTIVE:
        adj[n][c] += ins[d[n]]
