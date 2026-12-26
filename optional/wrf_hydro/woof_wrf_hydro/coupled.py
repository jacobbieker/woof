# WOOF-OPTIN: wrf-hydro
"""WRF's side of the WRF/WRF-Hydro coupling, around the ported routing units.

``wrf_cpl_HYDRO`` (hydro/CPL/WRF_cpl/module_wrf_HYDRO.F90 in WRF 4.7.1) and
the ``HYDRO_exe`` it calls (hydro/HYDRO_drv/module_HYDRO_drv.F90 :560-751),
on device, for one domain (WRF calls it only when ``num_nests < 1``):

* WRF sets ``HYDRO_dt = DTBL`` whenever the surface driver runs the LSM
  (module_surface_driver.F :2647 Noah, :3125 Noah-MP) and, right after
  surface_driver, calls ``wrf_drv_HYDRO`` when ``HYDRO_dt > 1``
  (dyn_em/module_first_rk_step_part1.F :1093-1097).  So the coupling
  interval is the LSM step.  DTRT_TER and DTRT_CH are snapped to divide it
  (module_wrf_HYDRO.F90 :133-176); DTCT starts at the namelist DTRT_CH
  (config.F90 :828).
* :meth:`WrfHydroCoupled.exchange` is one ``wrf_cpl_HYDRO`` call after HYDRO_ini:
  SMOIS, SH2O, INFXSRT and SOLDRAIN copied into the routing domain
  (:187-195), ``HYDRO_exe``, then SMOIS, SH2O and SFCHEADRT copied back
  (:204-210).
* ``HYDRO_exe`` in its order: disaggregate (SUBRTSWCRT or OVRTSWCRT),
  subsurface routing, overland routing (or, without it, RunoffAggregate of
  the subsurface spill onto INFXSRT), QSTRMVOLRT/LAKE_INFLORT for the step,
  the groundwater bucket, channel routing, aggregate, then SOLDRAIN and
  QSUBRT zeroed.

The static state is :mod:`woof_wrf_hydro.routing_domain`.  Ported for the
coupled run: SUBRTSWCRT and OVRTSWCRT (rt_option 1 and 2), channel_option 1
and 2 (Route_Link reaches, Muskingum and Muskingum-Cunge, woof_wrf_hydro.channel:
the reach branch of drive_CHANNEL with UDMP_OPT = 0, lake outlet reaches
routing level-pool or pass-through lakes, or lake_option 3's reservoirs, in
the reach branch's reservoir call; with UDMP_OPT = 1 the NWM user-defined
mapping, woof_wrf_hydro.udmp: RunOffDisag, drive_CHANNEL_RSL's lateral
inflow from udmap_file's weights and its reach loop, and the NHDPlus bucket
simp_gw_buck_nhd for GWBASESWCRT 1 and 4), channel_option 3
with level-pool or pass-through lakes or lake_option 3's persistence/level-pool
hybrid and RFC-forecast reservoirs (woof_wrf_hydro.reservoir_da), GWBASESWCRT
0, 1, 2 and 3.  GWBASESWCRT = 3 is the 2-D aquifer (woof_wrf_hydro.gw2d):
gw2d_ini after LandRT_ini, then in driveGwBaseflow gwSoilFlux (gwsoilcpl > 0),
gwstep and the surface excess onto the routing grid's ponded head, and the
channel-aquifer exchange after drive_CHANNEL (gwChanCondSw = 1); nothing
goes back to WRF but SMOIS/SH2O/SFCHEADRT (wrf_cpl_HYDRO's GWBASESWCRT = 3
block is empty).  As shipped, WRF 4.7.1 does not get that far: HYDRO_ini's
get_basn_area runs for every GWBASESWCRT > 0 and writes the bucket's
basns_area, which only GWBASESWCRT 1/2 allocate, and stops with a
segmentation fault.  This driver computes what follows (the oracle stands in
zero-length bucket arrays; none of it is read by the aquifer).  Refused by
name here or in the namelist mapper: UDMP_OPT = 1 with channel_option 3
or GWBASESWCRT = 2 or 3, channel_bypass, GWBASESWCRT = 3 with AGGFACTRT > 1 or gwsoilcpl > 0
without SUBRTSWCRT/OVRTSWCRT, the per-process binary restart (rst_bi_in or
rst_bi_out = 1), sys_cpl other than 2, rtFlag = 0 (no SUBRTSWCRT, OVRTSWCRT
or GWBASESWCRT), channel-only modes.

Restarts, as WRF-Hydro makes them (woof_wrf_hydro.restart_file): every
rst_dt minutes from the start (or, with rst_dt <= 0, at 00:00 on the first
of a month) HYDRO_out writes ``HYDRO_RST.<date>_DOMAIN<igrid>`` into the
output directory; a non-empty RESTART_FILE (relative to the namelist) is
read at the end of HYDRO_ini, the LSM grid's soil, ponding and drainage
too with rst_typ = 1, whose first exchange then keeps them in place of
WRF's (module_wrf_HYDRO.F90 :191-202); the bucket's levels with
GW_RESTART = 1; RSTRT_SWC = 1 zeroes the stream and lake accumulations after
the start time's output.  woof's own checkpoints carry more than a HYDRO_RST
file (:meth:`WrfHydroCoupled.checkpoint_arrays`): a resumed forecast takes
the words of one never stopped.

``version`` names the WRF-Hydro tree: ``"wrf_481"`` (the default) follows
WRF 4.8.1's hydro/, ``"wrf_471"`` (selectable) WRF 4.7.1's.  They differ in
one routed word: 4.8.1's reach commit keeps a Route_Link reservoir reach's
outflow (woof_wrf_hydro.channel), where 4.7.1 overwrites it with zero; 4.8.1
also reads ``diversions_file`` (woof_wrf_hydro.diversions: HYDRO_ini reads
a named file, and drive_CHANNEL_RSL diverts Muskingum-Cunge reaches' upstream
inflows with it).  Streamflow nudging (UDMP_OPT = 1, woof_wrf_hydro.nudging)
runs with or without temporal and bias persistence; with persistence a
``nudgingLastObs.<date>.nc`` file is read at the start and written beside
each HYDRO_RST file.

Output, at out_dt as HYDRO_out schedules it (with the t0 frame when
t0OutputFlag = 1): ``frxst_pts_out.txt`` in output_chrt's channel_option 3
format; a CHRTOUT-like NetCDF per frame (streamflow and head at every node,
WRF-Hydro's legacy names); an RTOUT-like NetCDF of the routing-grid fields
(zwattablrt, sfcheadsubrt, QSTRMVOLRT, SOIL_M).  The LSM-grid exchange fields
(SFCHEADRT, INFXSRT, SOLDRAIN) are the forecast's own history rows.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from woof.io.netcdf_serialization import NETCDF4_IO_LOCK

from . import grid_transform, namelist, routing_domain
from ._compile import raw_module

F = np.float32
_MODULE = None


def _k(name):
    global _MODULE
    if _MODULE is None:
        source = (Path(__file__).resolve().parent / "coupled.cu").read_text(encoding="utf-8")
        _MODULE = raw_module(source, ("--fmad=false", "--ftz=false"))
    return _MODULE.get_function(name)


def snap(routing_dt, hydro_dt):
    """module_wrf_HYDRO.F90 :133-152: a routing step that divides HYDRO_dt."""
    routing_dt, hydro_dt = F(routing_dt), F(hydro_dt)
    if routing_dt >= hydro_dt:
        return hydro_dt
    mm = int(hydro_dt / routing_dt)
    if F(F(mm) * routing_dt) < hydro_dt:
        return F(hydro_dt / F(mm))
    return routing_dt


def _nint(x) -> int:
    """Fortran's NINT: the nearest integer, halves away from zero."""
    import math

    x = float(x)
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


def refusals(cfg, groups):
    """What the coupled driver does not run, by name (before any file is read)."""
    nl = groups["hydro_nlist"]
    if int(nl.get("sys_cpl", 1)) != 2:
        raise namelist.UnportedOption(
            f"sys_cpl = {nl.get('sys_cpl', 1)!r}: wrf_cpl_HYDRO stops unless sys_cpl = 2 "
            "(\"sys_cpl should be 2.  Check hydro.namelist file.\")")
    if not (cfg.subsurface or cfg.overland or cfg.gwbaseswcrt):
        raise namelist.UnportedOption(
            "SUBRTSWCRT = OVRTSWCRT = GWBASESWCRT = 0: rtFlag is 0 (config.F90 :933) and "
            "wrf_cpl_HYDRO returns without routing anything")
    for key in ("rst_typ", "rst_bi_in", "rst_bi_out", "rstrt_swc", "gw_restart"):
        # config.F90 :265-283: "hydro.namelist ERROR: Invalid <key> specified"
        if int(nl.get(key, 0)) not in (0, 1):
            raise ValueError(f"{key} = {nl[key]!r}: WRF-Hydro stops (\"hydro.namelist ERROR: "
                             f"Invalid {key} specified\")")
    for key in ("rst_bi_in", "rst_bi_out"):
        if int(nl.get(key, 0)) == 1:
            raise namelist.UnportedOption(
                f"{key} = 1: the per-process binary restart (RESTART_IN_bi/RESTART_OUT_bi) is "
                "not ported; the NetCDF HYDRO_RST file (rst_bi_in = rst_bi_out = 0) is")
    if cfg.gwbaseswcrt == 3 and cfg.gwsoilcpl > 0 and not (cfg.subsurface or cfg.overland):
        raise namelist.UnportedOption(
            "gwsoilcpl > 0 without SUBRTSWCRT or OVRTSWCRT: gwSoilFlux reads the routing "
            "grid's soil moisture, which only disaggregateDomain fills")


class WrfHydroCoupled:
    """HYDRO_ini, then one :meth:`exchange` per LSM step."""

    def __init__(self, namelist_path, *, ix, jx, zs, vegtyp, soltyp, hydro_dt, start,
                 output_dir=None, version=namelist.VERSIONS[0]):
        import cupy as cp

        from . import baseflow, diffusive, levelpool, overland, subsurface

        path = Path(namelist_path).resolve()
        self.groups = namelist.parse(path.read_text(encoding="utf-8", errors="replace"))
        self.cfg = cfg = namelist.map_hydro_nlist(self.groups, version=version)
        refusals(cfg, self.groups)
        nl = self.groups["hydro_nlist"]
        self.dom = dom = routing_domain.build(cfg, self.groups, base=path.parent, ix=ix,
                                              jx=jx, zs=zs, vegtyp=vegtyp, soltyp=soltyp)
        hydro_dt = F(hydro_dt)
        if hydro_dt <= F(1):
            raise ValueError("HYDRO_dt <= 1 s: WRF calls wrf_drv_HYDRO only when HYDRO_dt > 1")
        self.dt = hydro_dt
        self.dtrt_ter = snap(cfg.dtrt_ter, hydro_dt)
        self.dtrt_ch = snap(cfg.dtrt_ch, hydro_dt)
        self.start = start
        self.elapsed = 0
        # HYDRO_rst_in's sincedate, RESTART_OUT_nc's Since_Date
        self.since_date = start
        # rt_domain's out_counts, his_out_counts and rst_counts (module_RT.F90 :512-514)
        self.out_counts, self.his_out_counts, self.rst_counts = 0, 0, 1
        # RT_DOMAIN%initialized: wrf_cpl_HYDRO's first call is the one rst_typ = 1 changes
        self.initialized = False
        # HYDRO_ini's HYDRO_out and RSTRT_SWC reset, made at the first exchange
        # (the state they read is the same until then)
        self.initial_output_pending = True
        self.restart_file = str(nl.get("restart_file", "") or "").strip()
        # read_rt_nlst: RESTART_FILE empty sets rst_typ to 0 (config.F90 :796)
        self.rst_typ = int(nl.get("rst_typ", 0)) if self.restart_file else 0
        self.rst_dt = float(nl.get("rst_dt", 0) or 0)
        self.rstrt_swc = int(nl.get("rstrt_swc", 0))
        self.gw_restart = int(nl.get("gw_restart", 0))
        if self.restart_file and not (path.parent / self.restart_file).is_file():
            # config.F90 :252-254
            raise routing_domain.MissingInput(
                f"RESTART_FILE {self.restart_file!r} (relative to {path.parent}): WRF-Hydro "
                "stops (\"hydro.namelist ERROR:= Hydro RESTART_FILE not found.\")")
        self.out_dt = int(nl.get("out_dt", 60)) * 60
        self.t0_output = int(nl.get("t0outputflag", 1)) == 1
        self.igrid = int(nl.get("igrid", 1))
        self.flags = {k: int(nl.get(k, 0)) for k in ("chrtout_domain", "rtout_domain",
                                                      "frxst_pts_out")}
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.out_counts = 0
        self.routing = cfg.subsurface or cfg.overland

        d = lambda a, t=cp.float32: cp.asarray(np.ascontiguousarray(a, t))  # noqa: E731
        ixrt, jxrt, nsoil = dom.ixrt, dom.jxrt, dom.nsoil
        self.shape, self.rt_shape = (jx, ix), (jxrt, ixrt)
        z = lambda shape=(jxrt, ixrt): cp.zeros(shape, cp.float32)  # noqa: E731
        # the LSM-side copies (RT_DOMAIN's SMC, SH2OX, INFXSRT, SOLDRAIN, SICE)
        self.smc, self.sh2ox, self.sice = (z((nsoil, jx, ix)) for _ in range(3))
        self.stc = z((nsoil, jx, ix))    # RT_DOMAIN's STC: WRF's TSLB, kept for HYDRO_RST
        self.infxsrt, self.soldrain, self.head_lsm = z((jx, ix)), z((jx, ix)), z((jx, ix))
        # disaggregateDomain's weights: LandRT_ini :1640-1641
        self.infxswgt = cp.full((jxrt, ixrt), F(1.0) / F(dom.aggfactrt * dom.aggfactrt),
                                cp.float32)
        self.sh2owgt = cp.ones((nsoil, jxrt, ixrt), cp.float32)
        self.static = dict(
            dist=d(dom.dist), dist9=d(dom.dist[8]), area_lsm=d(dom.dist_lsm[8]),
            smcmax1=d(dom.smcmax1), smcref1=d(dom.smcref1), smcwlt1=d(dom.smcwlt1),
            vegtyp=d(dom.vegtyp, cp.int32), soiltyp=d(dom.soiltyp, cp.int32),
            lksat=d(dom.lksat), nexp=d(dom.nexp), lksatfac=d(dom.lksatfac),
            ch_netrt=d(dom.ch_netrt, cp.int32), elrt=d(dom.elrt))
        # disaggregateDomain clears the lake mask under LSM water cells off
        # the channel network on every call (Noah_distr_routing.F90 :1162-1169);
        # the edit is static, so the routing units are built on its result.
        lake_mask = dom.lake_mask.copy()
        if self.routing:
            water = np.repeat(np.repeat(dom.vegtyp == dom.iswater, dom.aggfactrt, 0),
                              dom.aggfactrt, 1)
            lake_mask[water & (dom.ch_netrt <= 0)] = -9999
        self.lake_mask = d(lake_mask, cp.int32)
        self.gt_out = {k: z((nsoil, jxrt, ixrt)) for k in ("smcrefrt", "smcmaxrt", "smcwltrt",
                                                          "smcrt")}
        self.gt_out.update(infxsubrt=z(), lksatrt=z(), nexprt=z(),
                           soiltyprt=cp.zeros((jxrt, ixrt), cp.int32))
        self.sub = self.sstate = None
        if cfg.subsurface:
            self.sub = subsurface.SubsurfaceRouting(
                dt=hydro_dt, sldpth=dom.sldpth, zsoil=dom.zsoil, lksat=self.gt_out["lksatrt"],
                nexp=self.gt_out["nexprt"],
                soldep=cp.full((jxrt, ixrt), F(-1.0) * dom.zsoil[-1], cp.float32),
                slope=d(dom.slope), sdir=d(dom.sdir, cp.int32), dist=self.static["dist"],
                rt_option=cfg.rt_option)
        self.sstate = subsurface.SubsurfaceState.zeros(ixrt, jxrt)
        self.ostate = overland.OverlandState(
            head=z(), retention=d(dom.retention), to_channel=z(), to_lake=z(),
            boundary_flux=z(), totals=cp.zeros(3, cp.float32))
        self.qx, self.qy = z(), z()
        self.ov = None
        if cfg.overland:
            self.ov = overland.OverlandRouting(
                dist=self.static["dist"], slope=d(dom.slope), sdir=d(dom.sdir, cp.int32),
                roughness=d(dom.roughness), ch_netrt=self.static["ch_netrt"],
                lake_mask=self.lake_mask, rt_option=cfg.rt_option, sox=d(dom.sox),
                soy=d(dom.soy))
        self.qstrm_ts, self.qstrm_acc, self.lake_ts = z(), z(), z()
        self.qinflowbase = z()
        self.bucket = None
        self.udmap = self.nhd = self.nudging = None
        if cfg.udmp:
            # UDMP_OPT = 1: udmap_file's mapping and the NHDPlus bucket (woof_wrf_hydro.udmp)
            from .udmp import NhdBucket, UserDefinedMapping

            self.udmap = UserDefinedMapping(
                dom.udmp, nlinksl=dom.reaches["nlinksl"], ix=ix, jx=jx, agg=dom.aggfactrt,
                area_lsm=self.static["area_lsm"], dist9=self.static["dist9"],
                infxswgt=self.infxswgt, overland=cfg.overland, subsurface=cfg.subsurface)
            nl_ = dom.reaches["nlinksl"]
            self.qout_nhd = cp.zeros(nl_, cp.float32)   # qout_gwsubbas, 0 without a bucket
            if cfg.nudging:
                from .nudging import StreamNudging

                self.nudging = StreamNudging(self.groups, base=path.parent, reaches=dom.reaches,
                                             dt=int(F(hydro_dt)),   # lsmDt = nlst%dt
                                             channel_option=cfg.channel_option)
            if dom.nhd_buckets is not None:
                B = dom.nhd_buckets
                self.nhd = NhdBucket(B, mapping=self.udmap, basns_area=dom.udmp["basns_area"],
                                     gwbaseswcrt=cfg.gwbaseswcrt, bucket_loss=cfg.bucket_loss)
                self.z_nhd = d(B["z_init"])
                self.qin_nhd = cp.zeros(nl_, cp.float32)
                self.qloss_nhd = cp.zeros(nl_, cp.float32)
        elif cfg.gwbaseswcrt in (1, 2):
            b = dom.buckets
            self.bucket = baseflow.GroundwaterBucket(
                gwbaseswcrt=cfg.gwbaseswcrt, gwsubbasmsk=b["gwsubbasmsk"],
                basnsind=b["basnsind"], gw_strm_msk_lind=b["gw_strm_msk_lind"],
                basns_area=d(b["basns_area"]), c=d(b["c"]), ex=d(b["ex"]), z_mx=d(b["z_mx"]),
                pixct=d(baseflow.pixel_count(b["gw_strm_msk"], len(b["basnsind"]))),
                dist9=self.static["dist9"])
            nb = len(b["basnsind"])
            self.bucket_cells = d([np.float32((b["gwsubbasmsk"] == k).sum())
                                   for k in b["basnsind"]])
            self.z_gw = d(b["z_init"])
            self.qin_gw, self.qout_gw = cp.zeros(nb, cp.float32), cp.zeros(nb, cp.float32)
        self.gw2d = None
        if cfg.gwbaseswcrt == 3:
            # gw2d_allocate, readGW2d (routing_domain) and gw2d_ini with
            # nlst%dt = HYDRO_dt and nlst%dxrt0 (module_HYDRO_drv.F90 :1531-1536)
            from .gw2d import Gw2d

            G = dom.gw2d
            self.gw2d = Gw2d(ltype=G["ltype"], elev=G["elev"], bot=G["bot"], hycond=G["hycond"],
                             poros=G["poros"], ho=G["ho"], dx=F(cfg.dxrt), dt=hydro_dt,
                             aggfactrt=dom.aggfactrt)
            self.gw2d.init(gw_pre_cycles=cfg.gw_pre_cycles)
            self.gw_active = d(G["ltype"] == 1, cp.float32)
        self.channel = None
        self.reservoir_da = None
        self.reaches = cfg.channel and cfg.channel_option != 3
        if cfg.channel:
            net = dom.network
            lakes = levelpool.LevelPool.empty()
            if dom.lakes is not None:
                L = dom.lakes
                lakes = levelpool.LevelPool(
                    water_elevation=L["resht"], lake_opt=L["lake_opt"],
                    **{k: L[k] for k in levelpool._PROPS})
            self.reservoir_da = None
            if cfg.reservoir and dom.lakes is not None:
                # lake_option 3: LandRT_ini's per-lake reservoir types (module_RT :1184-1263)
                from .reservoir_da import ReservoirDA

                L = dom.lakes
                self.reservoir_da = ReservoirDA(
                    lake_ids=L["lake_id"], props={k: L[k] for k in levelpool._PROPS},
                    ifd=L["ifd"], nl=cfg.reservoir, start=start, base=path.parent)
        if self.reaches:
            self._init_reaches(dom, lake_mask, lakes)
        elif cfg.channel:
            self.channel = diffusive.DiffusiveWaveRouting(
                ch_netrt=dom.ch_netrt, lake_mskrt=lake_mask, ch_netlnk=net["ch_netlnk"],
                chanxi=net["chanxi"], chanyj=net["chanyj"], node_area=net["node_area"],
                from_node=net["from_node"],
                # pour points keep READ_CHROUTING1's -9999, which only TYPEL = 0
                # links read; the port's convention for "none" is 0
                to_node=np.where(net["to_node"] < 0, 0, net["to_node"]), typel=net["typel"],
                zelev=net["zelev"], chanlen=net["chanlen"], mannn=net["mannn"], so=net["so"],
                chsslp=net["chsslp"], bw=net["bw"], retdep_chan=F(0.001),
                dtrt_ch=self.dtrt_ch, dtct=F(cfg.dtrt_ch),
                gwbaseswcrt=3 if self.gw2d is not None else 0,
                gw_chan_cond_sw=cfg.gw_chan_cond_sw,
                gw_chan_cond_const_in=cfg.gw_chan_cond_const_in,
                gw_chan_cond_const_out=cfg.gw_chan_cond_const_out,
                lakenode=net["lakenode"], lakes=lakes,
                reservoir_type="lake_option_3" if self.reservoir_da is not None else "level_pool",
                reservoir_da=self.reservoir_da)
            n = len(net["chanxi"])
            self.hlink, self.cvol = d(net["hlink"]), d(net["cvol"])
            self.qlink1, self.qlateral = cp.zeros(n, cp.float32), cp.zeros(n, cp.float32)
        # HYDRO_ini's init_diversions (WRF 4.8.1): read whenever diversions_file is
        # named; drive_CHANNEL_RSL applies it on Muskingum-Cunge reaches only
        self.diversions = self._div_tables = None
        if cfg.io.get("diversions_file"):
            from .diversions import Diversions

            nudging_nl = self.groups.get("nudging_nlist", {})
            self.diversions = Diversions(
                cfg.io["diversions_file"], base=path.parent,
                # nlst%timeSlicePath: NUDGING_nlist's in a nudging build, else its default
                timeslice_path=nudging_nl.get("timeslicepath", "./nudgingTimeSliceObs/"),
                linkid=dom.reaches["linkid"] if self.reaches else [])
            if cfg.udmp and cfg.channel_option == 2 and self.diversions.active:
                self._div_tables = tuple(d(a, a.dtype) for a in self.diversions.tables())
        # nlst%DTCT where no diffusive channel carries it (config.F90 :828)
        self._dtct = F(cfg.dtrt_ch)
        self.budget_log = None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.restart_file:
            self._read_restart_file(path.parent / self.restart_file)
        self._fingerprint = self._static_fingerprint()

    def _read_restart_file(self, path):
        """HYDRO_rst_in: RESTART_IN_nc after the rest of HYDRO_ini."""
        import cupy as cp

        from . import restart_file

        got = restart_file.read(self, path, rst_typ=self.rst_typ, gw_restart=self.gw_restart)
        if got["his_out_counts"] is not None:
            self.his_out_counts = got["his_out_counts"]
        # DTCT = min(DTCT, DTRT_CH), or DTRT_CH when the file's is not positive
        # (module_HYDRO_io.F90 :6739-6744); DTRT_CH is the namelist's here,
        # before wrf_cpl_HYDRO snaps it
        dtct = got["DTCT"] if got["DTCT"] is not None else self.dtct()
        dtct = min(F(dtct), F(self.cfg.dtrt_ch)) if dtct > F(0) else F(self.cfg.dtrt_ch)
        if self.channel is not None and not self.reaches:
            self.channel.dtct[...] = cp.float32(dtct)
        else:
            self._dtct = F(dtct)
        since = got["Since_Date"]
        self.since_date = (datetime.strptime(since[:19], "%Y-%m-%d_%H:%M:%S")
                           if since else self.start)
        self.out_counts = 1              # RESTART_IN_nc's MPP_LAND "temporary fix"

    def resume_clock(self, elapsed_seconds) -> None:
        """A forecast resumed from a checkpoint without routing state, the
        routing restarted from RESTART_FILE: WRF-Hydro's clock starts at the
        resume time, as a WRF restart's does (startdate = olddate = the
        restart time).  lake_option 3's reservoirs read their observations
        from the start they were built with, and are refused here."""
        if self.reservoir_da is not None:
            raise ValueError("lake_option 3 reservoirs (reservoir_da) restarted from RESTART_FILE "
                             "into a resumed forecast: their observation clock is the forecast's "
                             "start, not the resume time")
        if not self.initial_output_pending or self.elapsed:
            raise ValueError("the routing has already run; its clock cannot move")
        self.start = self.start + timedelta(seconds=int(round(float(elapsed_seconds))))
        if self.since_date < self.start and not self.restart_file:
            self.since_date = self.start

    def dtct(self) -> np.float32:
        """nlst%DTCT: the diffusive wave's adaptive channel step, else DTRT_CH."""
        if self.channel is not None and not self.reaches:
            return F(self.channel.dtct.get()[0])
        return F(self._dtct)

    def now(self) -> datetime:
        """nlst%olddate: the routing's clock."""
        return self.start + timedelta(seconds=self.elapsed)

    def _initial_output(self):
        """The end of HYDRO_ini: HYDRO_out (with HYDRO_rst_out when restarted,
        which writes nothing at the start time), then RSTRT_SWC's reset."""
        # a restart whose file holds his_out_counts > 0 writes nothing (its
        # out_date is a whole output step after the start time)
        if self.his_out_counts == 0:      # HYDRO_out's outflag at the start time
            self.out_counts += 1
            self.his_out_counts += 1
            if self.t0_output and self.output_dir is not None:
                self._write_outputs()
        if self.rstrt_swc == 1:
            self.ostate.to_lake.fill(0)
            self.qstrm_acc.fill(0)
        self.initial_output_pending = False

    def _init_reaches(self, dom, lake_mask, lakes):
        """channel_option 1/2: ReachRouting over Route_Link's reaches, every
        link array max(NLINKS, NLINKSL) long (rt_allocate's nlinksize)."""
        import cupy as cp

        from . import channel

        R, net = dom.reaches, dom.network
        nl = R["nlinksl"]
        udmp = self.cfg.udmp
        # rt_allocate's nlinksize; under UDMP_OPT = 1 NLINKS counts the channel
        # pixels and is raised to NLINKSL (module_RT.F90 :77-81)
        nnodes = net["nnodes"] if udmp else len(net["chanxi"])
        ns = max(nnodes, nl)

        def pad(a, t=np.float32, fill=0):
            out = np.full(ns, fill, t)
            out[:len(a)] = np.asarray(a, t)
            return cp.asarray(out)

        lake_of = np.full(ns, -1, np.int64)
        lake_of[:nl] = np.where(R["lake_lookup"] > 0, R["lake_lookup"] - 1, -1)
        props = {k: pad(R[k]) for k in ("musk", "musx", "so", "chanlen", "mannn", "chsslp",
                                         "bw", "tw", "tw_cc", "n_cc", "channk")}
        # node pixels to reaches through LLINKIDINDX (routing_domain._reaches),
        # on the lake mask disaggregateDomain leaves
        if udmp:
            nodes = dict(ch_lnkrt_sl=np.zeros((1, 1), np.int64),
                         lake_mskrt=np.zeros((1, 1), np.int32), chanxi=np.ones(ns, np.int64),
                         chanyj=np.ones(ns, np.int64), node_area=cp.zeros(ns, cp.float32))
        else:
            nodes = dict(ch_lnkrt_sl=R["reach_sl"],
                         lake_mskrt=np.where(lake_mask > 0, R["lake_reach"], -9999),
                         chanxi=net["chanxi"], chanyj=net["chanyj"],
                         node_area=pad(net["node_area"]))
        self.channel = channel.ReachRouting(
            channel_option=self.cfg.channel_option, **nodes, linkid=R["linkid"],
            to_node=R["to_node"], nlinksl=nl, typel=pad(R["typel"], np.int32), lakes=lakes,
            lake_lookup=lake_of, version=self.cfg.version, reservoir_da=self.reservoir_da,
            rsl=udmp, **props)
        self.qlink1, self.qlink2 = pad(R["qlink1"]), pad(R["qlink2"])
        self.hlink = pad(R["hlink"], fill=-999.0)        # rt_allocate's HLINK = -999
        self.cvol = cp.zeros(ns, cp.float32)
        self.qlateral, self.velocity, self.qloss = (cp.zeros(ns, cp.float32) for _ in range(3))

    # -- the coupling call ---------------------------------------------------
    def exchange(self, *, smois, sh2o, infxsrt, soldrain, sfcheadrt, tslb=None) -> None:
        """One wrf_cpl_HYDRO call; ``smois``/``sh2o`` (nsoil, jx, ix) and
        ``sfcheadrt`` (jx, ix) are written in place.  ``tslb`` (nsoil, jx, ix),
        when given, is the soil temperature RT_DOMAIN's STC copies, which
        only HYDRO_RST files carry."""
        import cupy as cp

        if self.initial_output_pending:
            if self.nudging is not None:     # init_stream_nudging's lastObs read
                self.nudging.start(self.start)
            self._initial_output()
        if self.initialized or self.rst_typ != 1:
            # rst_typ = 1: the first call keeps the soil fields HYDRO_RST gave
            # (module_wrf_HYDRO.F90 :191-202)
            if tslb is not None:
                cp.copyto(self.stc, tslb)
            cp.copyto(self.smc, smois)
            cp.copyto(self.sh2ox, sh2o)
            cp.copyto(self.infxsrt, infxsrt)
            cp.copyto(self.soldrain, soldrain)
        before = self._budget_state() if self.budget_log is not None else None
        self._hydro_exe()
        cp.copyto(smois, self.smc)
        cp.copyto(sh2o, self.sh2ox)
        cp.copyto(sfcheadrt, self.head_lsm)
        if before is not None:
            self.budget_log.append(self._budget_terms(before))
        self.soldrain.fill(0)            # HYDRO_exe :746-747
        self.sstate.end_hydro_step()
        self.initialized = True

    def _hydro_exe(self) -> None:
        import cupy as cp

        cfg, s, o = self.cfg, self.static, self.ostate
        o.to_channel.fill(0)
        lake_dum = o.to_lake.copy()
        if self.routing:
            grid_transform.disaggregate(
                agg=self.dom.aggfactrt, iswater=self.dom.iswater, sldpth=self.dom.sldpth,
                sice=self.sice, smc=self.smc, sh2ox=self.sh2ox, infxsrt=self.infxsrt,
                area_lsm=s["area_lsm"], smcmax1=s["smcmax1"], smcref1=s["smcref1"],
                smcwlt1=s["smcwlt1"], vegtyp=s["vegtyp"], lksat=s["lksat"], nexp=s["nexp"],
                dist9=s["dist9"], infxswgt=self.infxswgt, lksatfac=s["lksatfac"],
                ch_netrt=s["ch_netrt"], sh2owgt=self.sh2owgt, elrt=s["elrt"],
                soiltyp=s["soiltyp"], lake_mskrt=self.lake_mask, out=self.gt_out)
        if self.udmap is not None and self.ov is None:
            self.udmap.disaggregate(self.infxsrt, self.udmap.landrunoff)   # RunOffDisag
        infx = self.gt_out["infxsubrt"]
        if self.sub is not None:
            g = self.gt_out
            self.sub.route(self.sstate, smc=g["smcrt"], smcmax=g["smcmaxrt"],
                           smcref=g["smcrefrt"], smcwlt=g["smcwltrt"], infiltration_excess=infx)
        if self.ov is not None:
            self.ov.route(o, infx, self.qx, self.qy, dt=self.dt, dtrt_ter=self.dtrt_ter)
            infx.fill(0)
        else:
            if self.udmap is not None:
                # UDMP_OPT = 1: landRunOff takes the subsurface's spill; INFXSRT
                # is not re-aggregated (HYDRO_exe :643-650)
                if self.sub is not None:
                    cp.copyto(self.udmap.landrunoff, infx)
            elif self.sub is not None:
                ix, jx = self.dom.ix, self.dom.jx
                _k("hyd_runoff_aggregate")((((ix * jx) + 127) // 128,), (128,), (
                    infx, self.infxsrt, np.int32(ix), np.int32(jx),
                    np.int32(self.dom.aggfactrt)))
            infx.fill(0)
            o.head.fill(0)
        cp.copyto(self.qstrm_ts, o.to_channel)
        self.qstrm_acc += self.qstrm_ts
        cp.subtract(o.to_lake, lake_dum, out=self.lake_ts)
        if self.nhd is not None:
            self.nhd.step(z=self.z_nhd, qin=self.qin_nhd, qout=self.qout_nhd,
                          qloss=self.qloss_nhd, soldrain=self.soldrain, dt=self.dt)
        if self.bucket is not None:
            self.bucket.step(z=self.z_gw, qin=self.qin_gw, qout=self.qout_gw,
                             qinflowbase=self.qinflowbase, infxsrt=self.infxsrt,
                             soldrain=self.soldrain, dt=self.dt,
                             ovrtswcrt=int(bool(cfg.overland)))
        gw = self.gw2d
        if gw is not None:
            # driveGwBaseflow's GWBASESWCRT = 3 arm (module_HYDRO_drv.F90 :837-874)
            g = self.gt_out
            gw.hydro_step(surface_head=o.head, gwsoilcpl=cfg.gwsoilcpl, elrt=s["elrt"],
                          soiltyp=g["soiltyprt"], smcrt=g["smcrt"], smcmaxrt=g["smcmaxrt"],
                          sldpth=self.dom.sldpth, zsoil=self.dom.zsoil)
        if self.udmap is not None:
            # drive_CHANNEL_RSL
            if self.nudging is not None:        # setup_stream_nudging(0) at nlst%olddate
                self.nudging.setup(self.start + timedelta(seconds=self.elapsed))
            self.udmap.lateral(qlateral=self.qlateral, qstrmvolrt=self.qstrm_ts,
                               qout_bucket=self.qout_nhd, dt=self.dt)
            self.channel.route_rsl(qlink1=self.qlink1, qlink2=self.qlink2, hlink=self.hlink,
                                   qlateral=self.qlateral, velocity=self.velocity,
                                   qloss=self.qloss, dt=self.dt, dtrt_ch=self.dtrt_ch,
                                   nudging=self.nudging, diversions=self._div_tables)
        elif self.reaches:
            self.channel.route(qlink1=self.qlink1, qlink2=self.qlink2, hlink=self.hlink,
                               qlateral=self.qlateral, velocity=self.velocity, qloss=self.qloss,
                               qstrmvolrt=self.qstrm_ts, qinflowbase=self.qinflowbase,
                               lakeinflort=self.lake_ts, dt=self.dt, dtrt_ch=self.dtrt_ch)
            if gw is not None:          # driveChannelRouting :986-994 (qgw_chanrt stays 0)
                gw.channel_exchange(gw_chan_cond_sw=cfg.gw_chan_cond_sw)
        elif self.channel is not None:
            self.channel.route(dt=self.dt, qstrmvolrt=self.qstrm_ts,
                               qinflowbase=self.qinflowbase, hlink=self.hlink, cvol=self.cvol,
                               qlink1=self.qlink1, qlateral=self.qlateral,
                               lakeinflort=self.lake_ts,
                               gw_head=gw.ho if gw is not None else None,
                               qgw_chanrt=gw.qgw_chanrt if gw is not None else None)
            if gw is not None:          # driveChannelRouting :986-994
                gw.channel_exchange(gw_chan_cond_sw=cfg.gw_chan_cond_sw)
        if self.routing:
            g = self.gt_out
            grid_transform.aggregate(
                agg=self.dom.aggfactrt, head_rt=o.head, dist9=s["dist9"], smcrt=g["smcrt"],
                smcmaxrt=g["smcmaxrt"], sice=self.sice, head_lsm=self.head_lsm,
                sh2ox=self.sh2ox, smc=self.smc, infxswgt=self.infxswgt, sh2owgt=self.sh2owgt)
        # HYDRO_time_adv, then HYDRO_out(did, 1): HYDRO_rst_out, then the history
        self.elapsed += int(round(float(self.dt)))
        self._restart_out()
        if self.elapsed == self._next_output():
            if self.output_dir is not None:
                self._write_outputs()
            self.out_counts += 1
            self.his_out_counts += 1

    def _restart_out(self):
        """HYDRO_rst_out (module_HYDRO_drv.F90 :54-125): a HYDRO_RST file every
        rst_dt minutes from the start (every step when the step is longer),
        and, with rst_dt <= 0, at 00:00:00 on the first of a month after the
        start.  Written into the output directory; without one the count
        still advances."""
        from . import restart_file

        now = self.now()
        if float(self.dt) > self.rst_dt * 60:        # nint(dt * rst_counts), REAL
            seconds = _nint(F(self.dt) * F(self.rst_counts))
        else:                                       # nint(rst_dt * 60 * rst_counts), REAL*8
            seconds = _nint(self.rst_dt * 60 * self.rst_counts)
        due = self.rst_dt > 0 and self.start + timedelta(seconds=seconds) == now
        if due:
            self.rst_counts += 1
        elif not (self.rst_dt <= 0 and now.day == 1 and (now.hour, now.minute, now.second)
                  == (0, 0, 0) and f"{self.start:%Y-%m-%d_%H:%M}" != f"{now:%Y-%m-%d_%H:%M}"):
            return
        if self.output_dir is not None:
            restart_file.write(self, self.output_dir / restart_file.file_name(now, self.igrid))
            if self.nudging is not None:       # output_nudging_last_obs (persistence only)
                self.nudging.write_last_obs(self.output_dir, now)

    def _next_output(self):
        step = int(round(float(self.dt))) if float(self.dt) > self.out_dt else self.out_dt
        return step * self.out_counts

    # -- state for digests and the water budget -----------------------------
    def digest_arrays(self) -> dict:
        out = {"wrf_hydro/elapsed": np.asarray(self.elapsed)}
        named = dict(smc=self.smc, sh2ox=self.sh2ox, head_lsm=self.head_lsm,
                     sh2owgt=self.sh2owgt, infxswgt=self.infxswgt, head_rt=self.ostate.head,
                     to_lake=self.ostate.to_lake, boundary_flux=self.ostate.boundary_flux,
                     zwattablrt=self.sstate.zwattablrt, qsubbdryrt=self.sstate.qsubbdryrt,
                     qstrm_acc=self.qstrm_acc, qinflowbase=self.qinflowbase)
        if self.bucket is not None:
            named.update(z_gw=self.z_gw, qin_gw=self.qin_gw, qout_gw=self.qout_gw)
        if self.nhd is not None:
            named.update(z_gw=self.z_nhd, qin_gw=self.qin_nhd, qout_gw=self.qout_nhd,
                         qloss_gw=self.qloss_nhd)
        if self.nudging is not None:
            named.update(nudge=self.nudging.nudge, **self.nudging.persistence_arrays())
        if self.gw2d is not None:
            g = self.gw2d
            named.update(gw_head=g.ho, gw_excess=g.excess, qsgwrt=g.qsgwrt, qdarcyrt=g.qdarcyrt,
                         qgw_chanrt=g.qgw_chanrt, smcrt=self.gt_out["smcrt"])
        if self.channel is not None:
            named.update(hlink=self.hlink, cvol=self.cvol, qlink1=self.qlink1,
                         qlateral=self.qlateral, resht=self.channel.lakes.resht,
                         qlakeo=self.channel.lakes.qlakeo)
            if self.reaches:
                named.update(qlink2=self.qlink2, velocity=self.velocity, qloss=self.qloss,
                             qlakei=self.channel.lakes.qlakei)
            else:
                named.update(dtct=self.channel.dtct)
            if self.reservoir_da is not None:
                named.update(reservoir_ri=self.reservoir_da.ri, reservoir_rf=self.reservoir_da.rf)
        out.update({f"wrf_hydro/{k}": v for k, v in named.items()})
        return out

    # -- woof checkpoints ---------------------------------------------------
    def checkpoint_arrays(self) -> dict:
        """Every array the routing carries from one exchange to the next,
        by name, the live device arrays (a resume writes into them in place).
        A woof checkpoint holds all of them, more than a HYDRO_RST file (which
        leaves out, for example, the reaches' lateral inflow and velocity, the
        bucket fluxes, the reservoirs' state and the aquifer's working head),
        so that a resumed run takes the same words as one never stopped."""
        named = dict(smc=self.smc, sh2ox=self.sh2ox, sice=self.sice, stc=self.stc,
                     infxsrt=self.infxsrt, soldrain=self.soldrain, head_lsm=self.head_lsm,
                     infxswgt=self.infxswgt, sh2owgt=self.sh2owgt, qx=self.qx, qy=self.qy,
                     qstrm_ts=self.qstrm_ts, qstrm_acc=self.qstrm_acc, lake_ts=self.lake_ts,
                     qinflowbase=self.qinflowbase)
        named.update({f"rt_{k}": v for k, v in self.gt_out.items()})
        st, o = self.sstate, self.ostate
        named.update(zwattablrt=st.zwattablrt, qsubrt=st.qsubrt, qsubbdryrt=st.qsubbdryrt,
                     qsubbdrytrt=st.qsubbdrytrt, head_rt=o.head, retention=o.retention,
                     to_channel=o.to_channel, to_lake=o.to_lake, boundary_flux=o.boundary_flux,
                     overland_totals=o.totals)
        if self.bucket is not None:
            named.update(z_gw=self.z_gw, qin_gw=self.qin_gw, qout_gw=self.qout_gw)
        if self.nhd is not None:
            named.update(z_nhd=self.z_nhd, qin_nhd=self.qin_nhd, qout_nhd=self.qout_nhd,
                         qloss_nhd=self.qloss_nhd)
        if self.udmap is not None:
            named.update(landrunoff=self.udmap.landrunoff)
            if self.nhd is None:
                named.update(qout_nhd=self.qout_nhd)
            if self.nudging is not None:
                named.update(nudge=self.nudging.nudge, **self.nudging.persistence_arrays())
            if self._div_tables is not None:
                # init_diversions' gauge flows, fixed when the run started
                named.update(diversion_kind=self._div_tables[0],
                             diversion_value=self._div_tables[1],
                             diversion_dest=self._div_tables[2])
        if self.gw2d is not None:
            g = self.gw2d
            named.update(gw_ho=g.ho, gw_h=g.h, gw_convgw=g.convgw, gw_excess=g.excess,
                         gw_qsgwrt=g.qsgwrt, gw_qdarcyrt=g.qdarcyrt, gw_qgw_chanrt=g.qgw_chanrt,
                         gw_qsgw=g.qsgw, gw_e=g.e, gw_hycond=g.hycond)
        if self.channel is not None:
            L = self.channel.lakes
            named.update(qlink1=self.qlink1, hlink=self.hlink, cvol=self.cvol,
                         qlateral=self.qlateral, lake_resht=L.resht, lake_qlakei=L.qlakei,
                         lake_qlakeo=L.qlakeo)
            if self.reaches:
                named.update(qlink2=self.qlink2, velocity=self.velocity, qloss=self.qloss)
            else:
                ch = self.channel
                named.update(dtct=ch.dtct, **{f"channel_work{k}": a for k, a in
                                              enumerate(ch._work)},
                             **{f"channel_lakework{k}": a for k, a in
                                enumerate(ch._lakework)})
            if self.reservoir_da is not None:
                named.update(reservoir_ri=self.reservoir_da.ri, reservoir_rf=self.reservoir_da.rf)
        return named

    def identity(self) -> dict:
        """What a resumed run must share with the checkpointed one: the tree,
        the routing options, the grids, the steps, the clock's origin and the
        static domain (a digest of what HYDRO_ini built)."""
        import dataclasses
        import json

        cfg = {k: v for k, v in dataclasses.asdict(self.cfg).items() if k != "io"}
        out = dict(version=self.cfg.version, config=cfg, lsm_shape=list(self.shape),
                   routing_shape=list(self.rt_shape), nsoil=int(self.dom.nsoil),
                   hydro_dt=float(self.dt), dtrt_ter=float(self.dtrt_ter),
                   dtrt_ch=float(self.dtrt_ch), start=self.start.isoformat(),
                   domain_sha256=self._fingerprint,
                   nudging=self.nudging.fingerprint() if self.nudging is not None else None)
        if self.diversions is not None:
            # the file and timeslice path it was read with (the flows themselves
            # are checkpoint arrays: a resume keeps the ones the run started with)
            out["diversions"] = dict(file=self.cfg.io["diversions_file"],
                                     applied=self._div_tables is not None)
        return json.loads(json.dumps(out, default=str))

    def _static_fingerprint(self) -> str:
        import hashlib

        h = hashlib.sha256()
        dom = self.dom
        parts = [dom.elrt, dom.ch_netrt, dom.slope, dom.sdir, dom.retention, dom.lake_mask,
                 dom.vegtyp, dom.soiltyp, dom.lksat, dom.nexp, dom.smcmax1, dom.smcref1,
                 dom.smcwlt1, dom.dist]
        for group in (dom.network, getattr(dom, "reaches", None), dom.lakes, dom.buckets,
                      dom.gw2d, dom.udmp, dom.nhd_buckets):
            if isinstance(group, dict):
                parts += [group[k] for k in sorted(group)
                          if isinstance(group[k], np.ndarray) and group[k].dtype != object]
        for a in parts:
            if a is None:
                continue
            a = np.ascontiguousarray(a)
            h.update(f"{a.dtype.str}{a.shape}".encode())
            h.update(a.tobytes())
        return h.hexdigest()

    def checkpoint_metadata(self) -> dict:
        """The clocks and counters a resume restores, and :meth:`identity`."""
        return dict(identity=self.identity(), elapsed=int(self.elapsed),
                    out_counts=int(self.out_counts), his_out_counts=int(self.his_out_counts),
                    rst_counts=int(self.rst_counts), initialized=bool(self.initialized),
                    initial_output_pending=bool(self.initial_output_pending),
                    since_date=self.since_date.isoformat(), dtct=float(self._dtct),
                    reservoir_time=(float(self.reservoir_da.time)
                                    if self.reservoir_da is not None else None),
                    gw2d_istep=int(self.gw2d.istep) if self.gw2d is not None else None,
                    nudging=self.nudging.state() if self.nudging is not None else None)

    def validate_checkpoint(self, metadata, arrays) -> None:
        """Raise ValueError naming what a checkpoint and this run do not share."""
        if not isinstance(metadata, dict) or "identity" not in metadata:
            raise ValueError("the checkpoint has no WRF-Hydro routing metadata")
        theirs, ours = metadata["identity"], self.identity()
        if theirs.get("version") != ours["version"]:
            raise ValueError(f"WRF-Hydro version is {theirs.get('version')!r} in the checkpoint "
                             f"and {ours['version']!r} in this run (--wrf-hydro-version)")
        a, b = theirs.get("config", {}), ours["config"]
        for key in sorted((set(a) | set(b)) - {"version"}):
            if a.get(key) != b.get(key):
                raise ValueError(f"WRF-Hydro routing option {key} is {a.get(key)!r} in the "
                                 f"checkpoint and {b.get(key)!r} in this run's hydro.namelist")
        for key in sorted((set(theirs) | set(ours)) - {"config", "version"}):
            if theirs.get(key) != ours.get(key):
                raise ValueError(f"WRF-Hydro {key} is {theirs.get(key)!r} in the checkpoint and "
                                 f"{ours.get(key)!r} in this run")
        want = self.checkpoint_arrays()
        missing, extra = sorted(set(want) - set(arrays)), sorted(set(arrays) - set(want))
        if missing or extra:
            raise ValueError(f"the checkpoint's WRF-Hydro routing state differs from this run's "
                             f"(missing {missing}, extra {extra})")
        for name, target in want.items():
            got = arrays[name]
            if tuple(got.shape) != tuple(target.shape) or np.dtype(got.dtype) != np.dtype(
                    target.dtype):
                raise ValueError(f"WRF-Hydro routing array {name} is {got.dtype}{tuple(got.shape)} "
                                 f"in the checkpoint and {target.dtype}{tuple(target.shape)} here")

    def restore_checkpoint(self, metadata, arrays, asarray=None) -> None:
        """Write a validated checkpoint into this run, in place."""
        import cupy as cp

        asarray = asarray or cp.asarray
        for name, target in self.checkpoint_arrays().items():
            target[...] = asarray(arrays[name])
        self.elapsed = int(metadata["elapsed"])
        self.out_counts = int(metadata["out_counts"])
        self.his_out_counts = int(metadata["his_out_counts"])
        self.rst_counts = int(metadata["rst_counts"])
        self.initialized = bool(metadata["initialized"])
        self.initial_output_pending = bool(metadata["initial_output_pending"])
        self.since_date = datetime.fromisoformat(metadata["since_date"])
        self._dtct = F(metadata["dtct"])
        if self.reservoir_da is not None:
            self.reservoir_da.time = float(metadata["reservoir_time"])
        if self.gw2d is not None:
            self.gw2d.istep = int(metadata["gw2d_istep"])
        if self.nudging is not None:
            self.nudging.restore_state(metadata["nudging"])

    def _sum(self, a, area=None):
        import cupy as cp

        a = a.astype(cp.float64)
        if area is not None:
            a = a * area.astype(cp.float64)
        return float(a.sum())

    def _budget_state(self):
        """Water on both grids in m3 (float64 sums), before HYDRO_exe."""
        import cupy as cp

        dz = cp.asarray(self.dom.sldpth.astype(np.float64)).reshape(-1, 1, 1)
        area = self.static["area_lsm"]
        soil = self._sum((self.smc.astype(cp.float64) * dz).sum(axis=0), area)
        st = dict(soil=soil, infxsrt=self._sum(self.infxsrt, area) / 1000.0,
                  soldrain=self._sum(self.soldrain, area) / 1000.0,
                  boundary_ov=self._sum(self.ostate.boundary_flux, self.static["dist9"]) / 1000.0,
                  boundary_sub=self._sum(self.sstate.qsubbdryrt) * float(self.dt),
                  to_lake=self._sum(self.ostate.to_lake, self.static["dist9"]) / 1000.0)
        if self.bucket is not None:
            # a bucket holds z (mm) over its basin's cells, ct * the mean cell area
            st["bucket"] = self._sum(self.z_gw * self.bucket_cells, self.bucket.area) / 1000.0
        if self.nhd is not None:      # z (m) over the reach's basin area, where it has a bucket
            st["bucket"] = self._sum(self.z_nhd * (self.nhd.mask == 1), self.nhd.area)
        if self.gw2d is not None:
            # the active aquifer's drainable water above its bottom (LTYPE = 1)
            g = self.gw2d
            st["gw2d"] = self._sum((g.ho.astype(cp.float64) - g.bot) * g.poros * self.gw_active,
                                   self.static["dist9"])
        if self.channel is not None:
            st["channel"] = self._sum(self.cvol)
        return st

    def _budget_terms(self, before):
        """One cycle's water budget: what the LSM handed over (soil water,
        ponded INFXSRT, SOLDRAIN) against what came back (soil water, SFCHEADRT)
        plus what left to the channel, lakes, domain edges and the bucket."""
        after = self._budget_state()
        area = self.static["area_lsm"]
        terms = dict(
            lsm_in=before["soil"] + before["infxsrt"],
            lsm_out=after["soil"] + self._sum(self.head_lsm, area) / 1000.0,
            to_channel=self._sum(self.qstrm_ts, self.static["dist9"]) / 1000.0,
            to_lake=after["to_lake"] - before["to_lake"],
            boundary_ov=-(after["boundary_ov"] - before["boundary_ov"]),
            boundary_sub=-(after["boundary_sub"] - before["boundary_sub"]),
            soldrain=before["soldrain"])
        if self.nhd is not None:
            terms["bucket_in"] = self._sum(self.qin_nhd)
            terms["bucket_out"] = self._sum(self.qout_nhd + self.qloss_nhd) * float(self.dt)
            terms["bucket_change"] = after["bucket"] - before["bucket"]
        if self.bucket is not None:
            terms["bucket_in"] = self._sum(self.qin_gw) * float(self.dt)
            terms["bucket_out"] = self._sum(self.qout_gw) * float(self.dt)
            terms["bucket_change"] = after["bucket"] - before["bucket"]
            terms["qinflowbase"] = self._sum(self.qinflowbase, self.static["dist9"]) / 1000.0
        if self.gw2d is not None:
            terms["gw2d_change"] = after["gw2d"] - before["gw2d"]
            terms["gw2d_excess"] = self._sum(self.gw2d.excess, self.static["dist9"])
        if self.channel is not None:
            terms["channel_change"] = after["channel"] - before["channel"]
        return terms

    # -- output --------------------------------------------------------------
    def history_planes(self) -> dict:
        """Routing-grid planes for the RTOUT-like file (host copies)."""
        return dict(zwattablrt=self.sstate.zwattablrt.get(), sfcheadsubrt=self.ostate.head.get(),
                    QSTRMVOLRT=self.qstrm_acc.get(), SOIL_M=self.gt_out["smcrt"].get())

    def streamflow(self):
        """(frxst id, lon, lat, q m3/s, head m) at every forecast point, in node order."""
        if self.channel is None:
            return []
        net = self.dom.network
        q, h = self.qlink1.get(), self.hlink.get()
        if self.reaches:
            # output_chrt's channel_option 1/2 points: reaches with a gage
            R = self.dom.reaches
            return [(R["gages"][k], float(R["chlon"][k]), float(R["chlat"][k]), float(q[k]),
                     float(h[k])) for k in range(R["nlinksl"]) if R["gages"][k].strip()]
        return [(int(net["frxst"][k]), float(net["chlon"][k]), float(net["chlat"][k]),
                 float(q[k]), float(h[k])) for k in range(len(q)) if net["frxst"][k] != -9999]

    def _write_outputs(self):
        when = self.start + timedelta(seconds=self.elapsed)
        stamp = when.strftime("%Y%m%d%H%M")
        if self.channel is not None and self.flags["frxst_pts_out"] == 1:
            hydro_time = when.strftime("%Y-%m-%d_%H:%M:%S")
            with (self.output_dir / "frxst_pts_out.txt").open("a") as fh:
                for pid, lon, lat, q, h in self.streamflow():
                    # output_chrt's FORMAT 117, or 118 (a gage name) for reaches
                    who = f" {pid:15s}" if self.reaches else f"{pid:7d}"
                    fh.write(f"{self.elapsed:8d},{hydro_time[:10]} {hydro_time[11:19]},"
                             f"{who},{lon:10.5f},{lat:8.5f},{q:9.3f},"
                             f"{q * 35.314666711511576:12.3f},{h:6.3f}\n")
        if self.channel is not None and self.flags["chrtout_domain"] == 1:
            self._write_chrtout(self.output_dir / f"{stamp}.CHRTOUT_DOMAIN{self.igrid}", when)
        if self.routing and self.flags["rtout_domain"] == 1:
            self._write_rtout(self.output_dir / f"{stamp}.RTOUT_DOMAIN{self.igrid}", when)

    def _write_chrtout(self, path, when):
        import netCDF4

        net = self.dom.network
        if self.reaches:                 # one station per Route_Link reach
            R = self.dom.reaches
            n = R["nlinksl"]
            rows = (("streamflow", self.qlink1.get()[:n], "f4", "m3 s-1"),
                    ("head", self.hlink.get()[:n], "f4", "m"),
                    ("velocity", self.velocity.get()[:n], "f4", "m s-1"),
                    ("feature_id", R["linkid"], "i8", "1"),
                    ("order", R["order"], "i4", "1"),
                    ("latitude", R["chlat"], "f4", "degrees_north"),
                    ("longitude", R["chlon"], "f4", "degrees_east"))
        else:
            n = len(net["chanxi"])
            rows = (("streamflow", self.qlink1.get(), "f4", "m3 s-1"),
                    ("head", self.hlink.get(), "f4", "m"),
                    ("order", net["order"], "i4", "1"),
                    ("latitude", net["chlat"], "f4", "degrees_north"),
                    ("longitude", net["chlon"], "f4", "degrees_east"),
                    ("frxst_pts", net["frxst"], "i4", "1"))
        with NETCDF4_IO_LOCK, netCDF4.Dataset(str(path), "w") as ds:
            ds.createDimension("station", n)
            ds.createDimension("time", 1)
            ds.model_output_valid_time = when.strftime("%Y-%m-%d_%H:%M:%S")
            ds.title = ("CHRTOUT-like channel output (WOOF's WRF-Hydro opt-in, channel_option "
                        f"{self.cfg.channel_option})")
            t = ds.createVariable("time", "i4", ("time",))
            t.units = f"seconds since {self.start:%Y-%m-%d %H:%M:%S}"
            t[:] = self.elapsed
            for name, data, dt, units in rows:
                v = ds.createVariable(name, dt, ("station",))
                v.units = units
                v[:] = data

    def _write_rtout(self, path, when):
        import netCDF4

        planes = self.history_planes()
        jxrt, ixrt = self.rt_shape
        with NETCDF4_IO_LOCK, netCDF4.Dataset(str(path), "w") as ds:
            ds.createDimension("time", 1)
            ds.createDimension("y", jxrt)
            ds.createDimension("x", ixrt)
            ds.createDimension("depth", self.dom.nsoil)
            ds.model_output_valid_time = when.strftime("%Y-%m-%d_%H:%M:%S")
            ds.title = "RTOUT-like routing-grid output (WOOF's WRF-Hydro opt-in)"
            t = ds.createVariable("time", "i4", ("time",))
            t.units = f"seconds since {self.start:%Y-%m-%d %H:%M:%S}"
            t[:] = self.elapsed
            # north-up rows, as Fulldom_hires.nc and WRF-Hydro's RTOUT files are
            for name, units in (("zwattablrt", "m"), ("sfcheadsubrt", "mm"),
                                ("QSTRMVOLRT", "mm")):
                v = ds.createVariable(name, "f4", ("time", "y", "x"))
                v.units = units
                v[0] = planes[name][::-1]
            v = ds.createVariable("SOIL_M", "f4", ("time", "depth", "y", "x"))
            v.units = "m3 m-3"
            v[0] = planes["SOIL_M"][:, ::-1]


def start_time(value) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
