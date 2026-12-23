"""SMS-3DTKE (``km_opt=5``) on the MPAS mesh: the device operators.

A woof extension, not an MPAS-A option (MPAS-A v8.4.2 has no SMS-3DTKE).
WRF 4.8.1 maths; design and mapping: docs/hex-km5.md.

The four column routines (heights/gradient, nonlocal_flux,
free_atmos_length, meso_length_scale) are the WRF route's kernels
(``woof/core/kernels/km5.cu``) run on a level-major ``(nz+1, 1, nCells)``
workspace. The mesh operators are ``woof/core/kernels/km5_hex.cu``.

Every field is a level-major C-order device array: cell fields ``(nz, nc)``
(``(nz+1, nc)`` at w-levels, d13/d23 included), edge fields ``(nz, ne)``,
surface fields ``(nc,)``. Connectivity is zero-based; the mesh must be
closed (global or doubly periodic).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from woof.core.kernels import get_kernel

F32 = np.float32
I32 = np.int32
_TPB = 128
# WRF's mixed scalars exclude these number and volume rows (woof.core.km5).
UNMIXED_SCALARS = frozenset(("nr", "ns", "ng", "nh", "qnr", "qns", "qng", "qnh", "qt", "qvolg"))


def _hex(name):
    return get_kernel("km5_hex", name)


def _wrf(name):
    return get_kernel("km5", name)


@dataclass(frozen=True)
class Sms3dtkeSettings:
    """WRF namelist controls the hex closure reads (WRF defaults)."""
    c_s: float = 0.25
    c_k: float = 0.15
    isfflx: int = 1
    tke_heat_flux: float = 0.0
    tke_drag_coefficient: float = 0.0
    tke_upper_bound: float = 1000.0
    gen481: bool = True

    @property
    def tke_seed(self) -> float:
        # tke_km's seed rule (woof.core.dycore._tke_seed, bl_pbl_physics = 0).
        if self.isfflx != 0:
            return 0.0
        if self.tke_drag_coefficient < 1.0e-10 and self.tke_heat_flux < 1.0e-10:
            return 1.0e-6
        return 0.0


class Sms3dtkeHex:
    """Resident workspaces and launchers for one mesh."""

    def __init__(self, *, cells_on_edge, edges_on_cell, n_edges_on_cell, dc_edge,
                 dv_edge, area_cell, angle_edge, coef_c2, coef_s2, coef_cs, coef_c,
                 coef_s, scale_del2, nz, settings: Sms3dtkeSettings | None = None):
        import cupy as cp
        self.cp = cp
        self.settings = settings or Sms3dtkeSettings()
        eoc = np.asarray(edges_on_cell)
        self.nc, self.maxedges = eoc.shape
        self.ne = int(np.asarray(cells_on_edge).shape[0])
        self.nz = int(nz)
        if self.nz < 3:
            raise ValueError("SMS-3DTKE needs at least three levels")
        def dev(x, t=np.float32):
            return cp.asarray(np.ascontiguousarray(np.asarray(x, dtype=t)))

        self.cells_on_edge = dev(cells_on_edge, np.int32)
        self.edges_on_cell = dev(eoc, np.int32)
        self.n_edges_on_cell = dev(n_edges_on_cell, np.int32)
        for name, value in (("dc_edge", dc_edge), ("dv_edge", dv_edge), ("area_cell", area_cell),
                            ("angle_edge", angle_edge), ("coef_c2", coef_c2), ("coef_s2", coef_s2),
                            ("coef_cs", coef_cs), ("coef_c", coef_c), ("coef_s", coef_s),
                            ("scale_del2", scale_del2)):
            setattr(self, name, dev(value))
        nec = np.asarray(n_edges_on_cell)
        coe = np.asarray(cells_on_edge)
        valid = np.arange(eoc.shape[1])[None, :] < nec[:, None]
        if np.any(coe[eoc[valid]] < 0) or np.any(coe >= self.nc):
            raise ValueError("SMS-3DTKE on hex needs a closed (global or periodic) mesh: "
                             "every edge of a solved cell must have two cells")
        own = coe[np.where(valid, eoc, 0), 0] == np.arange(self.nc)[:, None]
        sign = np.where(valid, np.where(own, 1.0, -1.0), 0.0).astype(np.float32)
        self.edge_sign = dev(sign)
        # Equal-area cell length: delxy = sqrt(dx/msft * dy/msft) with dx = dy = 1.
        self.msft = dev(1.0 / np.sqrt(np.asarray(area_cell, dtype=np.float64)))
        nc, ne, nzp = self.nc, self.ne, self.nz + 1
        def z(*shape, t=cp.float32):
            return cp.zeros(shape, dtype=t)

        self.ws = {name: z(nzp, nc) for name in (
            "theta", "rho", "up", "vp", "qv", "rdzw", "rdz", "p8w", "t8w", "zfull",
            "grad", "nlflux", "dlk", "elmin", "l_diss", "slope", "q", "solution", "d13", "d23")}
        for name in ("d11", "d22", "d33", "d12", "kmh", "khh", "kmv", "khv", "kmv_meso"):
            self.ws[name] = z(self.nz, nc)
        self.ws["qe"], self.ws["se"] = z(self.nz, ne), z(self.nz, ne)
        for name in ("gamu", "gamv", "hpbl", "hfx"):
            self.ws[name] = z(nc)
        self.ws["kpbl"] = z(nc, t=cp.int32)

    # -- launch geometry -------------------------------------------------
    def _cells(self, levels=1):
        return ((self.nc + _TPB - 1) // _TPB, 1, levels), (_TPB, 1, 1)

    def _wrf_call(self, name, args, *, levels=False):
        nz, nc = self.nz, self.nc
        grid = ((nc + _TPB - 1) // _TPB, 1, nz if levels else 1)
        _wrf(name)(grid, (_TPB, 1, 1), tuple(args) + tuple(I32(x) for x in (nz, 1, nc, 0, nc, 0, 1)))

    # -- the closure -------------------------------------------------------
    def prepare(self, *, theta_m, qv, rho_zz, zz, zgrid, ucell, vcell):
        w = self.ws
        grid, block = self._cells()
        _hex("km5h_prep")(grid, block, (
            theta_m, qv if qv is not None else theta_m, I32(qv is not None), rho_zz, zz, zgrid,
            ucell, vcell, w["theta"], w["rho"], w["up"], w["vp"], w["qv"], w["rdzw"], w["rdz"],
            w["p8w"], w["t8w"], I32(self.nz), I32(self.nc)))

    def columns(self, *, tke, ust, hfx, br, rmol, wspd):
        """heights/gradient, nonlocal_flux, free_atmos_length, meso_length_scale."""
        s, w = self.settings, self.ws
        w["hfx"][...] = hfx
        self._wrf_call("km5_heights_gradient", [w[x] for x in ("rdzw", "rdz", "theta", "p8w", "t8w",
                                                                  "zfull", "grad")])
        self._wrf_call("km5_nonlocal", [w["zfull"], w["theta"], w["up"], w["vp"], w["qv"], w["rho"],
                       ust, w["hfx"], br, self.msft, self.msft, wspd, w["nlflux"], w["gamu"],
                       w["gamv"], w["hpbl"], w["kpbl"], F32(1), F32(1), F32(461.6) / F32(287.0) - F32(1),
                       F32(0.4), I32(s.isfflx), F32(s.tke_heat_flux), I32(bool(s.gen481))])
        # nonlocal_flux leaves the top plane; tke_rhs reads k + 1.
        w["nlflux"][self.nz].fill(0)
        self._wrf_call("km5_free_length", [w["zfull"], w["rdzw"], w["theta"], tke, w["elmin"],
                       I32(bool(s.gen481))], levels=True)
        self._wrf_call("km5_meso_length", [w["zfull"], w["rdzw"], w["grad"], tke, w["qv"], w["rho"],
                       rmol, w["hpbl"], w["elmin"], w["hfx"], w["dlk"], I32(s.isfflx),
                       F32(s.tke_heat_flux), F32(0.4)])

    def deformation(self, *, u, v, w, ucell, vcell, zgrid):
        ws = self.ws
        grid, block = self._cells(self.nz)
        _hex("km5h_deform")(grid, block, (
            u, v, w, ucell, vcell, zgrid, self.coef_c2, self.coef_s2, self.coef_cs, self.coef_c,
            self.coef_s, self.edges_on_cell, self.n_edges_on_cell, self.cells_on_edge,
            *(ws[x] for x in ("d11", "d22", "d33", "d12", "d13", "d23")),
            I32(self.nz), I32(self.nc), I32(self.ne), I32(self.maxedges)))
        grid, block = self._cells(self.nz + 1)
        _hex("km5h_slope")(grid, block, (
            zgrid, self.edges_on_cell, self.n_edges_on_cell, self.cells_on_edge, self.dc_edge,
            ws["slope"], I32(self.nz), I32(self.nc), I32(self.maxedges)))

    def coefficients(self, *, tke):
        s, w = self.settings, self.ws
        grid, block = self._cells(self.nz)
        _hex("km5h_coefficients")(grid, block, (
            w["theta"], tke, w["grad"], w["rdzw"], w["d11"], w["d22"], w["d12"], w["slope"],
            self.msft, w["hpbl"], w["dlk"], w["kmh"], w["khh"], w["kmv"], w["khv"], w["kmv_meso"],
            F32(s.c_s), F32(s.c_k), F32(1 / 3), F32(s.tke_seed), I32(self.nz), I32(self.nc)))

    def tke_source(self, *, tke, bn2, ucell, vcell, rho_zz, fzm, fzp, ust, tend, dt):
        """Adds rho_zz times shear + buoyancy production into ``tend`` (nz, nc)."""
        s, w = self.settings, self.ws
        grid, block = self._cells(self.nz)
        _hex("km5h_tke_source")(grid, block, (
            w["theta"], tke, bn2, *(w[x] for x in ("d11", "d22", "d33", "d12", "d13", "d23")),
            ucell, vcell, w["kmh"], w["kmv"], w["khv"], rho_zz, w["rdzw"], fzm, fzp, self.msft,
            ust, w["hfx"], w["qv"], w["rho"], w["nlflux"], w["hpbl"], w["dlk"], w["l_diss"], tend,
            F32(dt), F32(s.c_k), F32(s.tke_drag_coefficient), F32(s.tke_heat_flux), I32(s.isfflx),
            I32(self.nz), I32(self.nc)))

    def implicit_scalar(self, var, tendency, *, kind, rho_zz, rdzw_zeta, fzm, fzp, qfx, dt):
        """kind 0 species, 1 vapour (QFX), 2 theta_m (NLFLUX, HFX), 3 TKE."""
        w = self.ws
        grid, block = self._cells()
        _hex("km5h_implicit_scalar")(grid, block, (
            var, tendency, w["kmv"] if kind == 3 else w["khv"], w["rho"], rho_zz, rdzw_zeta, fzm,
            fzp, w["rdz"], w["nlflux"], w["l_diss"], w["qv"], w["theta"], w["hfx"], qfx, w["q"],
            w["solution"], F32(dt), I32(kind), I32(self.nz), I32(self.nc)))

    def implicit_w(self, w_field, tendency, *, rho_zz, rdzu_zeta, fzm, fzp, dt):
        w = self.ws
        grid, block = self._cells()
        _hex("km5h_implicit_w")(grid, block, (
            w_field, tendency, w["kmh"], w["rho"], w["rdzw"], rho_zz, rdzu_zeta, fzm, fzp, w["q"],
            w["solution"], F32(dt), I32(self.nz), I32(self.nc)))

    def implicit_u(self, u, vt, tendency, *, rho_edge, rdzw_zeta, fzm, fzp, ust, dt):
        w = self.ws
        grid = ((self.ne + _TPB - 1) // _TPB, 1, 1)
        _hex("km5h_implicit_u")(grid, (_TPB, 1, 1), (
            u, vt, tendency, w["kmv"], w["kmv_meso"], w["rho"], w["rdz"], rho_edge, rdzw_zeta, ust,
            w["gamu"], w["gamv"], self.angle_edge, self.cells_on_edge, fzm, fzp, w["qe"], w["se"],
            F32(dt), I32(self.nz), I32(self.nc), I32(self.ne)))

    def horizontal_scalar(self, var, tendency, *, rho_edge, factor):
        """MPAS del2 edge diffusion with Kmh times ``factor``."""
        grid, block = self._cells(self.nz)
        _hex("km5h_horizontal_scalar")(grid, block, (
            var, tendency, self.ws["kmh"], rho_edge, self.edges_on_cell, self.n_edges_on_cell,
            self.cells_on_edge, self.edge_sign, self.dv_edge, self.dc_edge, self.area_cell,
            self.scale_del2, F32(factor), I32(self.nz), I32(self.nc), I32(self.ne),
            I32(self.maxedges)))

    def closure(self, *, theta_m, qv, rho_zz, zz, zgrid, ucell, vcell, u, v, w, tke, bn2,
                ust, hfx, br, rmol, wspd, fzm, fzp, tke_tend, dt):
        """The once-per-step closure up to the TKE source; K and L_DISS in ``ws``."""
        self.prepare(theta_m=theta_m, qv=qv, rho_zz=rho_zz, zz=zz, zgrid=zgrid,
                     ucell=ucell, vcell=vcell)
        self.columns(tke=tke, ust=ust, hfx=hfx, br=br, rmol=rmol, wspd=wspd)
        self.deformation(u=u, v=v, w=w, ucell=ucell, vcell=vcell, zgrid=zgrid)
        self.coefficients(tke=tke)
        self.tke_source(tke=tke, bn2=bn2, ucell=ucell, vcell=vcell, rho_zz=rho_zz, fzm=fzm,
                        fzp=fzp, ust=ust, tend=tke_tend, dt=dt)


__all__ = ["Sms3dtkeHex", "Sms3dtkeSettings", "UNMIXED_SCALARS"]
