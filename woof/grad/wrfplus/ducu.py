"""WRFPLUS's simplified cumulus TL/AD (cu_physics = 98, DUCUSCHEME; 4D-Var
L0, WRFDA's da_tl_model physics with ``cudt = 0``): WRFPLUS 4.7.1
wrftladj/module_cu_du.F (DUCU, DUCU1D), _tl.F (DUCU_D, DUCU1D_D) and
_ad.F (DUCU_B), as the cumulus driver calls it every step (TH = th_phy,
T = t_phy, QV, P = p_hyd, RHO, Z and DZ8W from phy_prep; XLV = xlv0).

Per column (the domain less a one-point ring: DUCU's own ``sz = 1``),
with ``qv`` floored at 1e-8 (its TL zeroed there):

- per level the moist static energy ``h``, the saturation ``qs`` and
  ``hs`` and ``x = xlv**2 qs/(cp rv t**2)``;
- per origin level ``ki`` a parcel of mass ``mp = alpha rho dz`` lifted
  through ``k = ki+1 .. kte``: dry adiabatic until it saturates (its
  dew point ``tdp``), then moist (``dt = (h(ki) - hs)/cp/(1 + x)``, the
  condensate ``cond(k) = mp (qp - qsp)``), the buoyancy summed until it
  falls under ``cincap``; cloud base ``kb``, top ``kt`` (the last level
  with ``dt >= 0``, or the first past it whose deficit shrinks);
- a triggered parcel (saturated, deeper than ``dpthmin``, positively
  buoyant somewhere, CAPE over ``capemin``) heats and moistens its top,
  subsides ``th`` and ``qv`` from ``kt - 1`` down to ``ki``, and rains its
  condensate from ``kt`` to the surface, evaporating below ``kb``.

Every branch (saturation, ``kb``, ``kt``, the exit, the trigger, the
evaporation cap) follows the base state, as DUCU_D/DUCU_B do.  The
parcels of every origin run at once (arrays over origin and column, a
loop over the lifted level); their tendencies are summed over the
origins, in another order than DUCU1D's origin loop (the words differ in
the last bits, the oracle test's tolerance).  The rain rate (PRATEC,
RAINCV) is not produced: nothing the window carries reads it.

Same conventions as :mod:`woof.grad.wrfplus.mkessler`; ``rthcuten`` and
``rqvcuten`` are overwritten on DUCU's columns and left on the ring.

On CUDA outside exact mode (:mod:`._fused`) :func:`_record` takes the
fused route instead: kernels/ducu.cu runs each (origin, column) parcel in
a thread, its base and TL in one kernel and its adjoint in another, and
sums the parcels over the origins in a fixed order (the words differ from
the tape route's in the last bits).  Columns over :data:`FUSED_NZ_MAX`
levels take the tape route.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from woof.core.constants import CP, EP2, G, RD, RV, SVP1, SVP2, SVP3, SVPT0

from . import _fused
from ._lintape import Tape, join
from ._mode import base_only_active

CU_STATE = ("rthcuten", "rqvcuten")
CU_ACTIVE = ("th", "t", "qv", "p", "rho", "z", "dz8w")
CU_PASSIVE = ()

#: module_cu_du.F's parameters
ALPHA, EPS, VFALL = 2.0e-5, 0.5, 5.0
CINCAP, CAPEMIN, DPTHMIN = -10.0, 10.0, 1000.0
QV_FLOOR = 1.0e-8
#: module_model_constants' XLV0 (the cumulus driver passes xlv = xlv0)
XLV0 = 3.15e6


@dataclass(frozen=True)
class CUGeometry:
    nz: int
    ny: int
    nx: int
    cp: float = CP
    rd: float = RD
    rv: float = RV
    g: float = G
    xlv: float = XLV0
    ep2: float = EP2
    svp1: float = SVP1
    svp2: float = SVP2
    svp3: float = SVP3
    svpt0: float = SVPT0

    def validate(self) -> None:
        if self.nz < 2:
            raise ValueError(f"nz must be >= 2, got {self.nz}")
        if min(self.ny, self.nx) < 3:
            raise ValueError(f"DUCU's one-point ring leaves no columns in {self.ny}x{self.nx}")

    @property
    def cols(self) -> tuple:
        return (slice(None), slice(1, self.ny - 1), slice(1, self.nx - 1))


def cu_shapes(geom: CUGeometry) -> dict:
    m = (geom.nz, geom.ny, geom.nx)
    return {n: m for n in CU_STATE + CU_ACTIVE}


def _prepare(geom, named) -> np.dtype:
    geom.validate()
    shapes = cu_shapes(geom)
    kinds = set()
    for label, name, a in named:
        if tuple(a.shape) != shapes[name]:
            raise ValueError(f"{label} {name}: shape {tuple(a.shape)}, expected {shapes[name]}")
        kinds.add(np.dtype(a.dtype))
    if len(kinds) != 1 or not kinds <= {np.dtype(np.float64), np.dtype(np.float32)}:
        raise TypeError(f"ducu runs in one of float64/float32, got {sorted(map(str, kinds))}")
    return kinds.pop()


def _levels(T, xp, b, d, g):
    """The column's per-level fields (DUCU1D's first loop) and the qv floor."""
    low = b["qv"] < QV_FLOOR
    qv = xp.where(low, xp.full_like(b["qv"], QV_FLOOR), b["qv"])
    t0, z, p0 = b["t"], b["z"], b["p"]
    arg1 = g.svp2 * (t0 - g.svpt0) / (t0 - g.svp3)
    es = 1000.0 * g.svp1 * xp.exp(arg1)
    qs = g.ep2 * es / (p0 - es)
    lv = {"qv": qv, "h": g.cp * t0 + g.g * z + g.xlv * qv, "qs": qs,
          "hs": g.cp * t0 + g.g * z + g.xlv * qs,
          "x": g.xlv * g.xlv * qs / (g.cp * g.rv * t0 * t0)}
    if not T.on:
        return lv, {}
    ld = {"qv": T.lin(((~low).astype(qv.dtype), d["qv"]))}
    ld["h"] = T.lin((g.cp, d["t"]), (g.g, d["z"]), (g.xlv, ld["qv"]))
    esd = T.lin((es * (g.svp2 * (g.svpt0 - g.svp3)) / (t0 - g.svp3) ** 2, d["t"]))
    pme = p0 - es
    ld["qs"] = T.lin((g.ep2 * p0 / (pme * pme), esd), (-g.ep2 * es / (pme * pme), d["p"]))
    ld["hs"] = T.lin((g.cp, d["t"]), (g.g, d["z"]), (g.xlv, ld["qs"]))
    ld["x"] = T.lin((g.xlv * g.xlv / (g.cp * g.rv * t0 * t0), ld["qs"]),
                    (-2.0 * lv["x"] / t0, d["t"]))
    return lv, ld


def _record(T, xp, b, geom: CUGeometry, d=None):
    """``d``: the inputs' tape variables (as :func:`mkessler._record`)."""
    if _fused.active(xp) and b["t"].shape[0] <= FUSED_NZ_MAX:
        return _fused_record(T, xp, b, geom, d)
    g = geom
    if d is None:
        d = {n: T.input(b[n].shape) for n in CU_ACTIVE}
    lv, ld = _levels(T, xp, b, d, g)
    K = b["t"].shape[0]
    dt_ = b["t"].dtype
    fl = lambda m: m.astype(dt_)                          # noqa: E731
    t0, z, dzq, rhoe, th0 = b["t"], b["z"], b["dz8w"], b["rho"], b["th"]
    qv0, h, qs, hs, x = lv["qv"], lv["h"], lv["qs"], lv["hs"], lv["x"]
    ki = xp.arange(K).reshape((K,) + (1,) * (t0.ndim - 1))
    zero = xp.zeros_like(t0)
    mp = ALPHA * rhoe * dzq
    mpd = T.lin((ALPHA * dzq, d["rho"]), (ALPHA * rhoe, d["dz8w"]))
    # ---- the lift, every origin at once (arrays over origin, column)
    alive = xp.ones(t0.shape, dtype=bool)
    isat = xp.zeros(t0.shape, dtype=bool)
    ipos = xp.zeros(t0.shape, dtype=bool)
    kt = xp.full(t0.shape, -1, dtype=xp.int32)
    kb = xp.full(t0.shape, -1, dtype=xp.int32)
    zt, zb, buoy, cape, dtm = zero, zero, zero, zero, zero
    qp, qpd = qv0, ld.get("qv")
    cond, condd = [zero], [None]
    for k in range(1, K):
        act = alive & (ki < k)
        tadp = t0 + g.g / g.cp * (z - z[k])
        ep = b["p"][k] * qv0 / (g.ep2 + qv0)
        lg = xp.log(0.001 * ep / g.svp1)
        tdp = (g.svpt0 - g.svp3 / g.svp2 * lg) / (1.0 - 1.0 / g.svp2 * lg)
        unsat = tadp >= tdp
        sat = act & ~unsat
        new = sat & ~isat
        kb = xp.where(new, k, kb)
        zb = xp.where(new, z[k] - 0.5 * dzq[k], zb)
        isat = isat | sat
        dh = h - hs[k]
        onex = 1.0 + x[k]
        dts = dh / g.cp / onex
        qsp = qs[k] + dh / g.xlv * x[k] / onex
        dtk = xp.where(unsat, tadp - t0[k], dts)
        cond.append(xp.where(sat, mp * (qp - qsp), zero))
        if T.on:
            s = fl(sat)
            dhd = T.lin((1.0, ld["h"]), (-1.0, T.pick(ld["hs"], k)))
            qspd = T.lin((1.0, T.pick(ld["qs"], k)), (x[k] / (g.xlv * onex), dhd),
                         (dh / g.xlv / (onex * onex), T.pick(ld["x"], k)))
            condd.append(T.lin((s * (qp - qsp), mpd), (s * mp, qpd), (-s * mp, qspd)))
            qpd = T.lin((s, qspd), (1.0 - s, qpd))
        else:
            condd.append(None)
        qp = xp.where(sat, qsp, qp)
        buoy = xp.where(act, buoy + g.g * dtk * dzq[k] / t0[k], buoy)
        cape = xp.where(act & (cape < buoy), buoy, cape)
        upd = act & ((dtk >= 0.0) | ((dtk < 0.0) & (dtm >= 0.0) & (xp.abs(dtk) < xp.abs(dtm))))
        kt = xp.where(upd, k, kt)
        zt = xp.where(upd, z[k] + 0.5 * dzq[k], zt)
        dtm = xp.where(act, dtk, dtm)
        out = act & (buoy < CINCAP)
        ipos = ipos | (act & ~out & (buoy > 0.0))
        alive = alive & ~out
    trig = isat & (zt - zb > DPTHMIN) & ipos & (cape > CAPEMIN)
    # ---- the cloud top's heating and moistening
    lev = xp.arange(K).reshape((K, 1) + (1,) * (t0.ndim - 1))
    oh = (lev == kt[None]) & trig[None]                   # (level, origin, column)
    ohf = fl(oh)

    def at_kt(a):
        return xp.where(oh, a[:, None], xp.zeros_like(ohf)).sum(axis=0)

    hs_t, x_t, qs_t, qv_t = at_kt(hs), at_kt(x), at_kt(qs), at_kt(qv0)
    th_t, t0_t, rho_t, dz_t = at_kt(th0), at_kt(t0), at_kt(rhoe), at_kt(dzq)
    one = xp.ones_like(t0)
    trf = fl(trig)
    t0s, dzs, rhos = xp.where(trig, t0_t, one), xp.where(trig, dz_t, one), xp.where(trig, rho_t, one)
    dh = h - hs_t
    onex = 1.0 + x_t
    dtt = dh / g.cp / onex
    dq = qs_t + dh / g.xlv * x_t / onex - qv_t
    den = rhos * dzs
    a_th = xp.where(trig, mp * (th_t / t0s) * dtt / den, zero)
    a_qv = xp.where(trig, mp * dq / den, zero)
    top_th = xp.where(oh, a_th[None], xp.zeros_like(ohf)).sum(axis=1)
    top_qv = xp.where(oh, a_qv[None], xp.zeros_like(ohf)).sum(axis=1)
    # ---- subsidence: k = kt-1 .. ki (levels 0 .. K-2)
    lo = lev[:-1]
    sub = trig[None] & (ki[None] <= lo) & (lo < kt[None])      # (K-1, O, column)
    subf = fl(sub)
    dlv = rhoe * dzq
    dth = th0[1:] - th0[:-1]
    dqv = qv0[1:] - qv0[:-1]
    s_th = xp.where(sub, mp[None] * dth[:, None] / dlv[:-1, None], xp.zeros_like(subf)).sum(axis=1)
    s_qv = xp.where(sub, mp[None] * dqv[:, None] / dlv[:-1, None], xp.zeros_like(subf)).sum(axis=1)
    if T.on:
        g_th, g_qv = d["th"], ld["qv"]
        gt = {n: T.gather(v, ohf) for n, v in (("hs", ld["hs"]), ("x", ld["x"]), ("qs", ld["qs"]),
                                                ("qv", g_qv), ("th", g_th), ("t", d["t"]),
                                                ("rho", d["rho"]), ("dz", d["dz8w"]))}
        dhd = T.lin((1.0, ld["h"]), (-1.0, gt["hs"]))
        dtd = T.lin((trf / (g.cp * onex), dhd), (-trf * dh / g.cp / (onex * onex), gt["x"]))
        dqd = T.lin((trf, gt["qs"]), (trf * x_t / (g.xlv * onex), dhd),
                    (trf * dh / g.xlv / (onex * onex), gt["x"]), (-trf, gt["qv"]))
        dend = T.lin((dzs, gt["rho"]), (rhos, gt["dz"]))
        r = th_t / t0s
        a_thd = T.lin((trf * r * dtt / den, mpd), (trf * mp * dtt / (den * t0s), gt["th"]),
                      (-trf * mp * r * dtt / (den * t0s), gt["t"]), (trf * mp * r / den, dtd),
                      (-a_th / den, dend))
        a_qvd = T.lin((trf * dq / den, mpd), (trf * mp / den, dqd), (-a_qv / den, dend))
        top_thd, top_qvd = T.scatter(a_thd, ohf), T.scatter(a_qvd, ohf)
        dlvd = T.lin((dzq, d["rho"]), (rhoe, d["dz8w"]))
        lo_d = T.pick(dlvd, slice(0, -1))

        def subs(f, fd):
            dfd = T.lin((1.0, T.pick(fd, slice(1, None))), (-1.0, T.pick(fd, slice(0, -1))))
            sh = (K - 1, 1) + tuple(t0.shape[1:])
            c = subf / dlv[:-1, None]
            v = T.lin((c * (f[1:] - f[:-1])[:, None], mpd),
                      (c * mp[None], T.reshape(dfd, sh)),
                      (-c * mp[None] * (f[1:] - f[:-1])[:, None] / dlv[:-1, None],
                       T.reshape(lo_d, sh)))
            return T.sum(v, axis=1)

        s_thd, s_qvd = subs(th0, g_th), subs(qv0, g_qv)
    # ---- the rain, kt down to the surface, evaporating below kb
    rrkp = zero
    rrkpd = None
    rain_th, rain_qv = [None] * K, [None] * K
    rain_thd, rain_qvd = [None] * K, [None] * K
    fac = xp.where(trig, th_t / t0s, zero)                # th0(kt)/t0(kt)
    for k in range(K - 1, -1, -1):
        act = trig & (k <= kt)
        rrk = rrkp + cond[k]
        ev0 = dzq[k] * rrkp / VFALL * EPS * (qs[k] - qv0[k])
        below = k < kb
        ev = xp.where(below, ev0, zero)
        capm = ~(rrk > ev)
        ev = xp.where(capm, rrk, ev)
        rrk = rrk - ev
        dk = dlv[k]
        rain_qv[k] = xp.where(act, ev / dk, zero).sum(axis=0)
        rain_th[k] = xp.where(act, g.xlv / g.cp * fac * ev / dk, zero).sum(axis=0)
        if T.on:
            af = fl(act)
            rrkd = T.lin((1.0, rrkpd), (1.0, condd[k]))
            bf = fl(below & ~capm)
            ev0d = T.lin((bf * EPS / VFALL * (qs[k] - qv0[k]) * rrkp, T.pick(d["dz8w"], k)),
                         (bf * EPS / VFALL * (qs[k] - qv0[k]) * dzq[k], rrkpd),
                         (bf * EPS / VFALL * dzq[k] * rrkp, T.pick(ld["qs"], k)),
                         (-bf * EPS / VFALL * dzq[k] * rrkp, T.pick(ld["qv"], k)))
            evd = T.lin((1.0, ev0d), (fl(capm), rrkd))
            dkd = T.pick(dlvd, k)
            qv_t_ = T.lin((af / dk, evd), (-af * ev / (dk * dk), dkd))
            rain_qvd[k] = T.sum(qv_t_, axis=0)
            c = g.xlv / g.cp
            th_t_ = T.lin((af * c * fac / dk, evd), (-af * c * fac * ev / (dk * dk), dkd),
                          (af * c * ev / (dk * t0s), gt["th"]),
                          (-af * c * fac * ev / (dk * t0s), gt["t"]))
            rain_thd[k] = T.sum(th_t_, axis=0)
            rrkpd = T.lin((af, T.lin((1.0, rrkd), (-1.0, evd))), (1.0 - af, rrkpd))
        rrkp = xp.where(act, rrk, rrkp)
    pad = xp.zeros_like(t0[:1])
    dthdt = top_th + xp.concatenate([s_th, pad]) - join(xp, rain_th, stack=True)
    dqvdt = top_qv + xp.concatenate([s_qv, pad]) + join(xp, rain_qv, stack=True)
    outd = {}
    if T.on:
        zl = T.lin(shape=pad.shape)
        rt = T.cat([T.reshape(v, (1,) + tuple(t0.shape[1:])) for v in rain_thd], axis=0)
        rq = T.cat([T.reshape(v, (1,) + tuple(t0.shape[1:])) for v in rain_qvd], axis=0)
        outd["rthcuten"] = T.lin((1.0, top_thd), (1.0, T.cat([s_thd, zl], axis=0)), (-1.0, rt))
        outd["rqvcuten"] = T.lin((1.0, top_qvd), (1.0, T.cat([s_qvd, zl], axis=0)), (1.0, rq))
    return d, {"rthcuten": dthdt, "rqvcuten": dqvdt}, outd


#: the fused kernels' level bound (their per-parcel branch masks are 64-bit);
#: a taller column takes the tape route
FUSED_NZ_MAX = 64


def _fused_launch(xp, K, C, dtype):
    """(kernel getter, grid, block) of kernels/ducu.cu for ``K`` levels and
    ``C`` columns: a block holds DUCU_CPB columns' origins (about 128
    threads; the origin-by-level sums and the 11 per-level quantities under
    48 KiB of shared memory)."""
    from .acoustic import _kernel
    size = np.dtype(dtype).itemsize
    cpb = max(1, min(128 // K, 49152 // ((K * (K + 1) + 11 * K) * size)))
    defines = (("DUCU_NZ", K), ("DUCU_CPB", cpb))
    grid = ((C + cpb - 1) // cpb,)
    return (lambda name: _kernel("ducu", name, dtype, defines)), grid, (K, cpb)


def _fused_params(g, dtype) -> tuple:
    r = np.dtype(dtype).type
    vals = (g.cp, g.rv, g.g, g.xlv, g.ep2, g.svp1, g.svp2, g.svp3, g.svpt0,
            1000.0 * g.svp1, g.g / g.cp, g.svp3 / g.svp2, 1.0 / g.svp2, g.xlv / g.cp,
            g.xlv * g.xlv, g.cp * g.rv)
    return tuple(r(v) for v in vals)


def _fused_record(T, xp, b, geom: CUGeometry, d=None):
    """:func:`_record` as kernels/ducu.cu's fused kernels (:mod:`._fused`):
    the base tendencies now and, when the tape is on, one
    :meth:`Tape.custom` statement whose TL and adjoint are the TL and AD
    kernels.  Capturable in a CUDA graph (device work only)."""
    shape = tuple(b["t"].shape)
    K = shape[0]
    C = int(np.prod(shape[1:], dtype=np.int64))
    dtype = b["t"].dtype
    base = [xp.ascontiguousarray(b[n]) for n in CU_ACTIVE]
    kern, grid, block = _fused_launch(xp, K, C, dtype)
    prm = _fused_params(geom, dtype)
    nc = np.int32(C)
    if getattr(T, "adjoint_only", False):
        # an adjoint's tape (its base tendencies unread): zeros stand in,
        # the AD kernel recomputes the base it needs
        rth, rqv = xp.zeros(shape, dtype), xp.zeros(shape, dtype)
    else:
        rth, rqv = xp.empty(shape, dtype), xp.empty(shape, dtype)
        kern("ducu_base")(grid, block, (*base, rth, rqv, nc, *prm))
    out = {"rthcuten": rth, "rqvcuten": rqv}
    if not T.on:
        return d, out, {}
    if d is None:
        d = {n: T.input(shape) for n in CU_ACTIVE}

    def tl(dxs):
        dxs = [xp.ascontiguousarray(a, dtype=dtype) for a in dxs]
        rthd, rqvd = xp.empty(shape, dtype), xp.empty(shape, dtype)
        kern("ducu_tl")(grid, block, (*base, *dxs, rthd, rqvd, nc, *prm))
        return [rthd, rqvd]

    def ad(gs):
        gs = [xp.zeros(shape, dtype) if a is None else xp.ascontiguousarray(a, dtype=dtype)
              for a in gs]
        ins = xp.empty((len(CU_ACTIVE),) + shape, dtype)
        kern("ducu_ad")(grid, block, (*base, *gs, *ins, nc, *prm))
        return list(ins)

    oth, oqv = T.custom([d[n] for n in CU_ACTIVE], [shape, shape], tl, ad)
    return d, out, {"rthcuten": oth, "rqvcuten": oqv}


def _cols(traj, geom):
    c = geom.cols
    return {n: traj[n][c] for n in CU_ACTIVE}


def cu_tl(state, pert_state, traj, pert, geom: CUGeometry, *, nl=True) -> None:
    """TL of DUCU: ``state`` (:data:`CU_STATE`, DUCU's columns) when
    ``nl``, ``pert_state`` from ``pert`` (:data:`CU_ACTIVE`)."""
    import cupy as cp
    tl = not base_only_active()
    names = [("traj", n, traj[n]) for n in CU_ACTIVE]
    names += [("state", n, state[n]) for n in CU_STATE]
    if tl:
        names += [("pert", n, pert[n]) for n in CU_ACTIVE]
    dtype = _prepare(geom, names)
    T = Tape(cp, dtype, on=tl)
    d, out, outd = _record(T, cp, _cols(traj, geom), geom)
    c = geom.cols
    if tl:
        r = T.tl({d[n]: pert[n][c].copy() for n in CU_ACTIVE})
        for n in CU_STATE:
            pert_state[n][c] = r[outd[n]]
    if nl:
        for n in CU_STATE:
            state[n][c] = out[n]


def cu_ad(adj_state, traj, adj, geom: CUGeometry) -> None:
    """Adjoint of :func:`cu_tl`: ``adj_state`` (zeroed on DUCU's columns)
    into ``adj`` (:data:`CU_ACTIVE`)."""
    import cupy as cp
    names = [("traj", n, traj[n]) for n in CU_ACTIVE]
    names += [("adj", n, adj_state[n]) for n in CU_STATE]
    names += [("adj", n, adj[n]) for n in CU_ACTIVE]
    dtype = _prepare(geom, names)
    T = Tape(cp, dtype, on=True)
    T.adjoint_only = True       # the fused route skips the unread base
    d, _, outd = _record(T, cp, _cols(traj, geom), geom)
    c = geom.cols
    cot = {}
    for n in CU_STATE:
        cot[outd[n]] = adj_state[n][c].copy()
        adj_state[n][c] = 0
    ins = T.ad(cot)
    for n in CU_ACTIVE:
        adj[n][c] += ins[d[n]]
