"""``ifs_gwd = 1`` on the WRF route: the IFS gravity-wave drag (woof.core.ifs_gwd) beside the PBL scheme.

At the PBL cadence, after the PBL scheme and any WRF terrain drag, on the same pre-PBL atmosphere:

* the Lott-Miller subgrid-orography scheme (``GWDRAG``) forms its coefficients from the IFS subgrid-orography
  statics (``IFS_HSTD``, ``IFS_GAMMA``, ``IFS_THETA``, ``IFS_SIG``; woof.static.ifs_sso), and
  :func:`woof.core.ifs_gwd.apply_sso` applies them over the PBL interval, implicitly in the blocking term, as the
  IFS vertical diffusion treats them (here after the WRF PBL scheme, not inside its solve);
* the non-orographic scheme (``GWDRAG_WMS``) runs at its own step (SUGWWMS's GTPHYGWWMS: one hour, or two model
  steps when the step is longer) and its tendencies are held between calls, as CALLPAR holds NOGW.

Both are formed on earth-relative winds (the statics' orientation is from east): the grid winds are rotated with
the domain's sina/cosa and the tendencies rotated back.  They join RUBLTEN/RVBLTEN, the PBL slot's A-grid momentum
rates.  The IFS levels run top to bottom, WRF's bottom to top: the columns are flipped on the way in and out.
The reference pressures (SUGWD's levels, SUGWWMS's 450 hPa launch level) are the domain's hybrid coordinate at a
101325 Pa surface.  The schemes' dissipation heating (the IFS adds it in its vertical diffusion and as -(u du +
v dv)/cp for the non-orographic drag) is not applied.
GWDRAG_WMS, as in the IFS, deposits the momentum flux still left at the model top in the top layer; the IFS top is
0.01 hPa where little is left, a WRF top (commonly 50 hPa) takes much more: on a 12 km Alps domain (GFS 2026-12-31
12Z, 1 h) the top level's u moved by 4.9 m/s rms against the same run without the drag, the lowest levels by
1.2-2.2 m/s with the blocking.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from woof.static.orographic import IFS_SSO_FIELDS


@dataclass
class IfsGwdDrag:
    hstd: object
    gamma: object
    theta: object
    sig: object
    gelat: object
    levels: dict
    nlev: int
    wms_step: float
    #: ifs_spp's HSDT (woof.ensemble.ifs_spp): (label, seed) until the first call builds the pattern.
    spp_hsdt: object = None
    spp_scale: float = 1.0
    held_u: object = None
    held_v: object = None
    next_wms: float = field(default=-1.0)

    def apply(self, atmosphere, du, dv, *, sina, cosa, dx, dt: float, elapsed: float, model_dt: float) -> None:
        """Add both schemes' tendencies into ``du``/``dv`` ((nz, ny, nx) float32, in place)."""
        import cupy as cp
        from woof.core import ifs_gwd

        nz, ny, nx = du.shape
        n = ny * nx
        f64 = lambda a: cp.asarray(a, dtype=cp.float64)
        flip = lambda a, k: f64(a).reshape(k, n)[::-1]
        ug, vg = f64(atmosphere["u"]).reshape(nz, n), f64(atmosphere["v"]).reshape(nz, n)
        s, c = f64(sina).reshape(n), f64(cosa).reshape(n)
        ue, ve = ug * c - vg * s, vg * c + ug * s
        u, v = cp.ascontiguousarray(ue[::-1]), cp.ascontiguousarray(ve[::-1])
        t = cp.ascontiguousarray(flip(atmosphere["temperature"], nz))
        ap = cp.ascontiguousarray(flip(atmosphere["pressure"], nz))
        aph = cp.ascontiguousarray(flip(atmosphere["p_interface"], nz + 1))
        zi = f64(atmosphere["z_interface"]).reshape(nz + 1, n)
        zf = 0.5 * (zi[:-1] + zi[1:])
        geo_abs = cp.ascontiguousarray((ifs_gwd.RG * zf)[::-1])
        geo_sfc = cp.ascontiguousarray((ifs_gwd.RG * (zf - zi[0]))[::-1])
        hstd = self.hstd
        if self.spp_hsdt is not None:
            hstd = self._perturbed_hstd(ny, nx, dx, dt)
        sso = ifs_gwd.gwdrag(aph, ap, geo_sfc, t, u, v, hstd, self.gamma, self.theta, self.sig,
                             levels=self.levels, xp=cp)
        du_e, dv_e = ifs_gwd.apply_sso(u, v, sso["soteu"], sso["sotev"], sso["sobeta"], float(dt))
        if self.held_u is None or float(elapsed) >= self.next_wms:
            gaw = cp.asarray(ifs_gwd.gaw_from_dx(np.broadcast_to(np.asarray(cp.asnumpy(cp.asarray(dx)),
                                                                            np.float64), (ny, nx)).ravel()))
            wms = ifs_gwd.gwdrag_wms(t, u, v, ap, aph, geo_abs, self.gelat, gaw, levels=self.levels,
                                     tstep=float(model_dt), xp=cp)
            self.held_u, self.held_v = wms["tenu"], wms["tenv"]
            self.next_wms = (np.floor(float(elapsed) / self.wms_step) + 1.0) * self.wms_step
        tu = (du_e + self.held_u)[::-1]
        tv = (dv_e + self.held_v)[::-1]
        # back to grid-relative
        du += (tu * c + tv * s).reshape(nz, ny, nx).astype(du.dtype)
        dv += (tv * c - tu * s).reshape(nz, ny, nx).astype(dv.dtype)


def _perturbed_hstd_impl(self, ny, nx, dx, dt):
    """HSDT: the subgrid standard deviation times exp(mu + xmag psi) (CALLPAR), one pattern draw per call."""
    import cupy as cp
    from woof.ensemble import ifs_spp
    if not isinstance(self.spp_hsdt, ifs_spp.IfsSppPattern):
        seed = int(self.spp_hsdt)
        d = float(np.max(np.asarray(cp.asnumpy(cp.asarray(dx)), np.float64)))
        self.spp_hsdt = ifs_spp.IfsSppPattern("HSDT", (ny, nx), dx=d, dy=d, dt=float(dt), seed=seed)
    psi = cp.asarray(self.spp_hsdt.advance(), dtype=cp.float64).reshape(-1)
    return self.hstd * ifs_spp.factor("HSDT", psi, scale=self.spp_scale, xp=cp)


IfsGwdDrag._perturbed_hstd = _perturbed_hstd_impl


def reference_levels(state, nz: int) -> tuple[np.ndarray, np.ndarray]:
    """IFS-ordered (top to surface) hybrid A, B of the domain's w levels: p = c3f mu + c4f + p_top with
    mu = p_s - p_top gives A = c4f + p_top (1 - c3f), B = c3f."""
    import cupy as cp
    c3f = np.asarray(cp.asnumpy(cp.asarray(state.c3f)), np.float64)[: nz + 1]
    c4f = np.asarray(cp.asnumpy(cp.asarray(state.c4f)), np.float64)[: nz + 1]
    ptop = float(state.p_top)
    return (c4f + ptop * (1.0 - c3f))[::-1].copy(), c3f[::-1].copy()


def build_ifs_gwd(state, cfg, static, latitude) -> IfsGwdDrag:
    """The domain's :class:`IfsGwdDrag`, its statics on the device; refused by name without them."""
    import cupy as cp
    from woof.core import ifs_gwd

    have = static if static is not None else {}
    missing = [name for name in IFS_SSO_FIELDS if have.get(name) is None]
    if missing:
        raise ValueError(
            f"ifs_gwd = 1 on grid_id = {cfg.grid_id} needs the static field(s) {', '.join(missing)}, which this "
            "domain's prepared static data does not carry; prepare it again with ifs_gwd = 1, so the static "
            "build adds them from the 30-arc-second terrain (woof.static.ifs_sso)")
    lat = have.get("XLAT_M") if have.get("XLAT_M") is not None else latitude
    if lat is None:
        raise ValueError(f"ifs_gwd = 1 on grid_id = {cfg.grid_id}: the route hands no latitude (XLAT_M), which "
                         "the non-orographic scheme's tropical launch-flux factor reads")
    shape = tuple(np.shape(have["IFS_HSTD"]))
    if shape != tuple(state.mup.shape):
        raise ValueError(
            f"ifs_gwd = 1 on grid_id = {cfg.grid_id}: the IFS subgrid-orography statics are {shape} where this "
            f"state's columns are {tuple(state.mup.shape)} (a tiled rank, a streamed slab or a corridor); the drag "
            "reads them column for column, so it would drag the wrong columns")
    nz = int(np.shape(state.znu)[0])
    vah, vbh = reference_levels(state, nz)
    levels = ifs_gwd.setup_levels(vah, vbh)
    col = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64).reshape(-1))
    return IfsGwdDrag(hstd=col(have["IFS_HSTD"]), gamma=col(have["IFS_GAMMA"]), theta=col(have["IFS_THETA"]),
                      sig=col(have["IFS_SIG"]), gelat=col(np.deg2rad(np.asarray(cp.asnumpy(cp.asarray(lat)),
                                                                              np.float64)).reshape(shape)),
                      levels=levels, nlev=nz, wms_step=ifs_gwd.wms_timestep(float(cfg.dt)),
                      spp_hsdt=(int(getattr(cfg, "ifs_spp_seed", 0)) if "HSDT" in _spp_labels(cfg) else None),
                      spp_scale=float(getattr(cfg, "ifs_spp_scale", 1.0)))


def _spp_labels(cfg):
    from woof.ensemble import ifs_spp
    return ifs_spp.labels(getattr(cfg, "ifs_spp", ""))
