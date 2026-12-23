# WOOF-OPTIN: wrf-hydro
"""WRF-Hydro's user-defined mapping (UDMP_OPT = 1) on device (``udmp.cu``).

The NWM path of WRF-Hydro (hydro/ in WRF 4.7.1 and 4.8.1, identical with
diversions off), on one MPP_LAND process, around the reach routing it
shares with UDMP_OPT = 0 (:class:`woof_wrf_hydro.channel.ReachRouting` with
``rsl=True``):

* :meth:`UserDefinedMapping.disaggregate` is RunOffDisag (HYDRO_exe step 1
  with OVRTSWCRT = 0): INFXSRT spread onto the routing grid as landRunOff.
* :meth:`UserDefinedMapping.lateral` is drive_CHANNEL_RSL's lateral inflow:
  each reach's udmap_file cells (landRunOff, OVRTSWCRT = 0) and channel
  pixels (QSTRMVOLRT, OVRTSWCRT or SUBRTSWCRT on) weighted, summed REAL*8,
  then the reach's bucket outflow added.
* :class:`NhdBucket` is simp_gw_buck_nhd: one bucket per Route_Link reach
  with a GWBUCKPARM row, filled by the reach's weighted SOLDRAIN, draining by
  the exponential bucket (GWBASESWCRT = 1), its area-normalised form (4) or
  passing through (2), with bucket_loss's Loss fraction.

The mapping itself is host data read once
(:func:`woof_wrf_hydro.routing_domain._udmp`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._compile import raw_module

_TPB = 128
_MODULE = None


def _k(name):
    global _MODULE
    if _MODULE is None:
        kernels = Path(__import__("woof.core.kernels", fromlist=["x"]).__file__).parent
        here = Path(__file__).resolve().parent
        source = ((kernels / "glibc_flt64.cuh").read_text(encoding="utf-8") + "\n"
                  + (here / "udmp.cu").read_text(encoding="utf-8"))
        _MODULE = raw_module(source, ("--fmad=false", "--ftz=false"))
    return _MODULE.get_function(name)


def _g(n):
    return ((max(int(n), 1) + _TPB - 1) // _TPB,)


class UserDefinedMapping:
    def __init__(self, mapping, *, nlinksl, ix, jx, agg, area_lsm, dist9, infxswgt,
                 overland, subsurface):
        import cupy as cp

        m = mapping
        d = lambda a, t: cp.asarray(np.ascontiguousarray(a, t) if len(a) else np.zeros(1, t))  # noqa: E731
        self.nlocal = int(m["nlocal"])
        self.nlinksl = int(nlinksl)
        self.cstart, self.ccell = d(m["cell_start"], np.int32), d(m["cell"], np.int32)
        self.cw, self.carea = d(m["cell_weight"], np.float32), d(m["cell_area"], np.float32)
        self.gstart, self.gcell = d(m["grid_start"], np.int32), d(m["grid"], np.int32)
        self.gw, self.garea = d(m["grid_weight"], np.float32), d(m["grid_area"], np.float32)
        self.to_link = d(m["local_to_link"], np.int32)
        self.ix, self.jx, self.agg = int(ix), int(jx), int(agg)
        self.area_lsm, self.dist9, self.infxswgt = area_lsm, dist9, infxswgt
        self.cells_on = np.int32(not overland)
        # the grids exist only when UDMP_ini's ter_rt_flag was set (OVRTSWCRT or
        # SUBRTSWCRT = 1); drive_CHANNEL_RSL loops over them when either is on
        self.grids_on = np.int32(bool(overland or subsurface))
        self.landrunoff = cp.zeros((jx * agg, ix * agg), cp.float32)

    def disaggregate(self, lsm, out) -> None:
        """RunOffDisag: ``lsm`` (jx, ix) onto ``out`` (jxrt, ixrt)."""
        n = self.ix * self.jx * self.agg * self.agg
        _k("udmp_disag")(_g(n), (_TPB,), (lsm, self.area_lsm, self.infxswgt, self.dist9, out,
                                          np.int32(self.ix), np.int32(self.jx),
                                          np.int32(self.agg)))

    def lateral(self, *, qlateral, qstrmvolrt, qout_bucket, dt) -> None:
        """drive_CHANNEL_RSL's QLateral (m3/s per reach) from this step's
        landRunOff and QSTRMVOLRT, plus the reaches' bucket outflow."""
        qlateral.fill(0)
        if self.nlocal:
            _k("udmp_lateral")(_g(self.nlocal), (_TPB,), (
                self.cstart, self.ccell, self.cw, self.carea, self.gstart, self.gcell, self.gw,
                self.garea, self.to_link, self.landrunoff, qstrmvolrt, np.float32(dt),
                self.cells_on, self.grids_on, qlateral, np.int32(self.nlocal)))
        _k("udmp_add_bucket")(_g(self.nlinksl), (_TPB,), (qlateral, qout_bucket,
                                                          np.int32(self.nlinksl)))


class NhdBucket:
    """simp_gw_buck_nhd over the reaches' buckets (GWBASESWCRT 1, 2 or 4)."""

    def __init__(self, params, *, mapping: UserDefinedMapping, basns_area, gwbaseswcrt,
                 bucket_loss):
        import cupy as cp

        if gwbaseswcrt not in (1, 2, 4):
            raise ValueError("the NHD bucket is GWBASESWCRT 1, 2 or 4")
        d = lambda a, t=np.float32: cp.asarray(np.ascontiguousarray(a, t))  # noqa: E731
        self.map = mapping
        self.sw, self.loss_on = int(gwbaseswcrt), int(bool(bucket_loss))
        self.mask = d(params["mask"], np.int32)
        self.c, self.ex = d(params["coeff"]), d(params["expon"])
        self.zmax, self.loss = d(params["zmax"]), d(params["loss"])
        self.area = d(basns_area)
        n = mapping.nlinksl
        self.n = n
        self.runoff2x = cp.zeros_like(mapping.landrunoff)
        self.net_perc = cp.zeros(n, cp.float32)

    def step(self, *, z, qin, qout, qloss, soldrain, dt) -> None:
        """One simp_gw_buck_nhd call: z (REAL levels, m), qin (m3), qout and
        qloss (m3/s) per reach are written."""
        m = self.map
        m.disaggregate(soldrain, self.runoff2x)
        self.net_perc.fill(0)
        if m.nlocal:
            _k("nhd_perc")(_g(m.nlocal), (_TPB,), (m.cstart, m.ccell, m.cw, m.carea, m.to_link,
                                                    self.runoff2x, self.net_perc,
                                                    np.int32(m.nlocal)))
        _k("nhd_bucket")(_g(self.n), (_TPB,), (
            self.mask, self.net_perc, self.area, self.c, self.ex, self.loss, self.zmax, z, qin,
            qout, qloss, np.float32(dt), np.int32(self.sw), np.int32(self.loss_on),
            np.int32(self.n)))
