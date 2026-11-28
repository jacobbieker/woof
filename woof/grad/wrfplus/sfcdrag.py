"""Surface drag TL/AD (bl_pbl_physics = 98, WRFPLUS's SURFDRAGSCHEME;
4D-Var L0, WRFDA's da_tl_model physics): WRFPLUS 4.7.1
wrftladj/module_bl_surface_drag.F (SURFACE_DRAG), _tl.F (G_SURFACE_DRAG)
and _ad.F (SURFACE_DRAG_B), as the PBL driver calls it (u_phy, v_phy and
z from phy_prep; the tendencies zeroed first).

Per column, for each wind component: the lowest level's speed ``v0 =
sqrt(u_phy**2 + v_phy**2)``, a drag coefficient ``cd`` (0.01 over land,
``xland < 1.5``; over water ``1e-4 v0`` held to [0.001, 0.003]; 0.003
where ``xland`` differs from the column's west neighbour (u) or south
neighbour (v)), the stress ``tao = cd v0 u_phy(kts)`` and, at every level
whose height above the terrain ``zh = z - ht`` is under 1000 m, ``rublten
-= zwt 0.5 tao/1000`` with ``zwt = 2 (1000 - zh)/1000``.  The branches
(the speed clamps, the 1000 m test) follow the base state.

The neighbour test of the first column and row reads ``xland(0, j)`` and
``xland(i, 0)``, outside the domain (module_bl_surface_drag_tl.F, the
``xland(i-1, j)`` and ``xland(i, j-1)`` reads): WRF's memory there holds
the halo's value; :attr:`SDGeometry.edge_xland` stands in for it (0, an
unfilled halo, by default, which gives the edge columns ``cd = 0.003``).

Same conventions as :mod:`woof.grad.wrfplus.mkessler`; the routine
overwrites ``rublten`` and ``rvblten`` (mass points) on every column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._lintape import Tape
from ._mode import base_only_active

SD_STATE = ("rublten", "rvblten")
SD_ACTIVE = ("u_phy", "v_phy", "z")
SD_PASSIVE = ("xland", "ht")


@dataclass(frozen=True)
class SDGeometry:
    nz: int
    ny: int
    nx: int
    edge_xland: float = 0.0

    def validate(self) -> None:
        for name in ("nz", "ny", "nx"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")


def sd_shapes(geom: SDGeometry) -> dict:
    m = (geom.nz, geom.ny, geom.nx)
    return {"rublten": m, "rvblten": m, "u_phy": m, "v_phy": m, "z": m,
            "xland": (geom.ny, geom.nx), "ht": (geom.ny, geom.nx)}


def _prepare(geom, named) -> np.dtype:
    geom.validate()
    shapes = sd_shapes(geom)
    kinds = set()
    for label, name, a in named:
        if tuple(a.shape) != shapes[name]:
            raise ValueError(f"{label} {name}: shape {tuple(a.shape)}, expected {shapes[name]}")
        kinds.add(np.dtype(a.dtype))
    if len(kinds) != 1 or not kinds <= {np.dtype(np.float64), np.dtype(np.float32)}:
        raise TypeError(f"sfcdrag runs in one of float64/float32, got {sorted(map(str, kinds))}")
    return kinds.pop()


def _drag(T, xp, comp, compd, u1, u1d, v1, v1d, xland, prev, z, zd, ht):
    """One component's tendency (and its tape variable)."""
    arg1 = u1 ** 2 + v1 ** 2
    v0 = xp.sqrt(arg1)
    same = xp.abs(xland - prev) < 1.0e-10
    land = xland < 1.5
    lo = 0.001 < 1.0e-4 * v0               # cd = max(0.001, 1e-4 v0)
    cdw = xp.where(lo, 1.0e-4 * v0, xp.full_like(v0, 0.001))
    hi = cdw > 0.003
    cdw = xp.where(hi, xp.full_like(v0, 0.003), cdw)
    cd = xp.where(same, xp.where(land, xp.full_like(v0, 0.01), cdw), xp.full_like(v0, 0.003))
    tao = cd * v0 * comp
    zh = z - ht[None]
    near = zh < 1000.0
    zwt = 2.0 * (1000.0 - zh) / 1000.0
    zero = xp.zeros_like(z)
    out = xp.where(near, zero - zwt * 0.5 * tao[None] / 1000.0, zero)
    if not T.on:
        return out, None
    nz0 = arg1 != 0.0
    safe = xp.where(nz0, v0, xp.ones_like(v0))
    v0d = T.lin((xp.where(nz0, u1 / safe, zero[0]), u1d), (xp.where(nz0, v1 / safe, zero[0]), v1d))
    slope = (same & ~land & lo & ~hi).astype(z.dtype)            # cd = 1e-4 v0
    cdd = T.lin((slope * 1.0e-4, v0d))
    taod = T.lin((v0 * comp, cdd), (cd * comp, v0d), (cd * v0, compd))
    f = near.astype(z.dtype)
    # - 0.5 (zwtd tao + zwt taod)/1000, zwtd = -2 zhd/1000
    outd = T.lin((f * (0.5 * 2.0 / 1000.0 / 1000.0) * tao[None], zd),
                 (-f * 0.5 * zwt / 1000.0, taod))
    return out, outd


def _record(T, xp, b, geom: SDGeometry, d=None):
    """``d``: the inputs' tape variables (as :func:`mkessler._record`)."""
    if d is None:
        d = {n: T.input(b[n].shape) for n in SD_ACTIVE}
    u1, v1 = b["u_phy"][0], b["v_phy"][0]
    u1d, v1d = T.pick(d["u_phy"], 0), T.pick(d["v_phy"], 0)
    xl = b["xland"]
    edge = xp.full_like(xl[:, :1], geom.edge_xland)
    west = xp.concatenate([edge, xl[:, :-1]], axis=1)
    south = xp.concatenate([xp.full_like(xl[:1], geom.edge_xland), xl[:-1]], axis=0)
    ru, rud = _drag(T, xp, u1, u1d, u1, u1d, v1, v1d, xl, west, b["z"], d["z"], b["ht"])
    rv, rvd = _drag(T, xp, v1, v1d, u1, u1d, v1, v1d, xl, south, b["z"], d["z"], b["ht"])
    return d, {"rublten": ru, "rvblten": rv}, {"rublten": rud, "rvblten": rvd}


def sd_tl(state, pert_state, traj, pert, geom: SDGeometry, *, nl=True) -> None:
    """TL of SURFACE_DRAG: ``state`` (:data:`SD_STATE`, overwritten) when
    ``nl``, ``pert_state`` from ``pert`` (:data:`SD_ACTIVE`)."""
    import cupy as cp
    tl = not base_only_active()
    names = [("traj", n, traj[n]) for n in SD_ACTIVE + SD_PASSIVE]
    names += [("state", n, state[n]) for n in SD_STATE]
    if tl:
        names += [("pert", n, pert[n]) for n in SD_ACTIVE]
    dtype = _prepare(geom, names)
    T = Tape(cp, dtype, on=tl)
    d, out, outd = _record(T, cp, traj, geom)
    if tl:
        r = T.tl({d[n]: pert[n] for n in SD_ACTIVE})
        for n in SD_STATE:
            pert_state[n][...] = r[outd[n]]
    if nl:
        for n in SD_STATE:
            state[n][...] = out[n]


def sd_ad(adj_state, traj, adj, geom: SDGeometry) -> None:
    """Adjoint of :func:`sd_tl`: ``adj_state`` (zeroed) into ``adj``."""
    import cupy as cp
    names = [("traj", n, traj[n]) for n in SD_ACTIVE + SD_PASSIVE]
    names += [("adj", n, adj_state[n]) for n in SD_STATE]
    names += [("adj", n, adj[n]) for n in SD_ACTIVE]
    dtype = _prepare(geom, names)
    T = Tape(cp, dtype, on=True)
    d, _, outd = _record(T, cp, traj, geom)
    cot = {}
    for n in SD_STATE:
        cot[outd[n]] = adj_state[n].copy()
        adj_state[n][...] = 0
    ins = T.ad(cot)
    for n in SD_ACTIVE:
        adj[n] += ins[d[n]]
