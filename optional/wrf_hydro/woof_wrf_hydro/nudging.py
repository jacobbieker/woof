# WOOF-OPTIN: wrf-hydro
"""WRF-Hydro's streamflow nudging (``&NUDGING_nlist``) on Route_Link reaches.

WRF-Hydro nudges only in drive_CHANNEL_RSL, so only with UDMP_OPT = 1
(module_channel_routing.F90 :1857, :2004, :2073 in 4.8.1; the same in
4.7.1), in a build with WRF_HYDRO_NUDGING; here the ``&NUDGING_nlist``
group stands for that build.  This is hydro/nudging/module_stream_nudging.F90
and module_nudging_io.F90 on one MPP_LAND process, with or without
temporal persistence:

* :class:`StreamNudging` is ``init_stream_nudging``: the reach gauges
  (Route_Link's ``gages``), the nudging parameters of the domain's gauges
  (``nudgingParamFile``: stationId, R, G, tau, in the file's order), each
  gauge's reach, and the reaches it affects -- itself with weight 1, or,
  when any gauge's R reaches half its reach's length, the reaches within R
  along the channel up- and downstream (``netwkReExFile``'s traversal) with
  the Cressman weight (R^2 - d^2) / (R^2 + d^2).
* :meth:`StreamNudging.setup` is ``setup_stream_nudging(0)`` at the start of
  each drive_CHANNEL_RSL call: the window of 15-minute observation times
  (the step's start rounded to 15 minutes, tau before and after), shifted
  as the clock moves, each new time read once from
  ``timeSlicePath/<time>.15min.usgsTimeSlice.ncdf`` (stations off the domain
  dropped; quality = discharge_quality / 100, zero outside [0, 1] or for a
  discharge <= 0 or >= 90000); the window is flattened into each reach's
  contributions in WRF's order.
* :meth:`StreamNudging.nudge` is ``nudge_term_all`` after each substep's
  commit (the device kernel ``nudging.cu``); the reach's nudge of the last
  substep is added to its upstream inflows in the next Muskingum-Cunge call
  (``nudge_apply_upstream_muskingumCunge``, ``channel.cu``).
* ``temporalPersistence = .true.`` (read_rt_nlst's default): each gauge keeps
  its last ``nLastObs`` observations of quality 1 with the modelled flow at
  their time (the lastObs window, updated in nudge_term_link before the
  link's terms), and a gauge's reach with no observation weight within tau
  takes the persisted nudge: the last observation's error decaying with
  nudgingParamFile's ``expCoeff`` for the month and the ``qThresh`` class
  of the flow, plus, with ``persistBias``, the bias of the window's
  observation/model pairs (``maxAgePairsBiasPersist``,
  ``minNumPairsBiasPersist``, ``invDistTimeWeightBias``,
  ``biasWindowBeforeT0``, ``noConstInterfBias``).  :meth:`StreamNudging.start`
  is init_stream_nudging's ``nudgingLastObs`` read at the routing's start
  (``nudgingLastObsFile``, or ``nudgingLastObs.<start>.nc``; it also gives
  the reaches' last nudges), :func:`write_last_obs` is
  output_nudging_last_obs beside each HYDRO_RST file.  As in WRF-Hydro, a
  nudgingParamFile without the monthInd, threshInd and threshCatInd
  dimensions (or with threshCatInd != threshInd + 1) turns persistence off.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from ._compile import raw_module

F = np.float32
_TPB = 128
_MODULE = None
RESOLUTION = 15                 # obsResolutionInt (minutes)
MISSING_GAGE = " " * 15
#: missingLastObsTime
MISSING_TIME = "9999999999999999999"
#: lastObs times are held as seconds after EPOCH (int32); MISSING is missingLastObsTime
EPOCH = datetime(2000, 1, 1)
MISSING = 2 ** 31 - 1
#: NUDGING_nlist keys (config.F90 :648-655) and read_rt_nlst's defaults (:686-697)
KEYS = {"nudgingparamfile": "DOMAIN/nudgingParams.nc", "netwkreexfile": "DOMAIN/netwkReExFile.nc",
        "readtimesliceparallel": True, "temporalpersistence": True, "persistbias": False,
        "biaswindowbeforet0": False, "nudginglastobsfile": "",
        "timeslicepath": "./nudgingTimeSliceObs/", "nlastobs": 960,
        "minnumpairsbiaspersist": 8, "maxagepairsbiaspersist": -99999,
        "invdisttimeweightbias": False, "noconstinterfbias": False}


def _k(name):
    global _MODULE
    if _MODULE is None:
        kernels = Path(__import__("woof.core.kernels", fromlist=["x"]).__file__).parent
        here = Path(__file__).resolve().parent
        source = ((kernels / "glibc_flt32.cuh").read_text(encoding="utf-8") + "\n"
                  + (here / "nudging.cu").read_text(encoding="utf-8"))
        _MODULE = raw_module(source, ("--fmad=false", "--ftz=false"))
    return _MODULE.get_function(name)


def _ids(raw, n):
    """CHARACTER(15) station ids from a NetCDF char array (NULs read as blanks)."""
    a = np.asarray(raw)
    if a.dtype.kind == "S" and a.ndim == 2:
        rows = [b"".join(r).decode("ascii", "replace") for r in a.reshape(n, -1)]
    else:
        rows = [(v.decode("ascii", "replace") if isinstance(v, bytes) else str(v))
                for v in a.reshape(-1)]
    return [r.replace("\0", " ")[:15].ljust(15) for r in rows]


def _stamp(t: datetime) -> str:
    return t.strftime("%Y-%m-%d_%H:%M:%S")


def _parse(s: str) -> datetime:
    return datetime.strptime(s[:19], "%Y-%m-%d_%H:%M:%S")


def round_resolution_minute(time: datetime, resolution=RESOLUTION) -> datetime:
    """module_date_utils_nudging.F90 :1288-1322, in REAL."""
    inv = F(F(1.0) / F(resolution))
    the_minute = F(F(time.minute) + F(F(time.second) / F(60.0)))
    res = F(the_minute * inv)
    if F(res - F(math.floor(res))) >= F(0.5):
        res = F(math.ceil(res))
    if F(res - F(math.floor(res))) < F(0.5):
        res = F(math.floor(res))
    res = F(res / inv)
    diff = (int(np.rint(res)) - int(math.floor(the_minute))) * 60
    return time.replace(second=0) + timedelta(seconds=diff)


class StreamNudging:
    def __init__(self, groups, *, base: Path, reaches, dt, channel_option):
        import cupy as cp
        import netCDF4

        # the group's keys and temporalPersistence are checked by namelist.map_hydro_nlist
        nl = {**KEYS, **groups.get("nudging_nlist", {})}

        def path(key):
            p = Path(str(nl[key]).strip())
            return p if p.is_absolute() else base / p

        self.channel_option = int(channel_option)
        n = int(reaches["nlinksl"])
        self.n = n
        gages = list(reaches["gages"])
        self.gaged = np.asarray([g != MISSING_GAGE for g in gages], np.int32)
        node_ids = [g for g in gages if g != MISSING_GAGE]
        node_link = [k + 1 for k, g in enumerate(gages) if g != MISSING_GAGE]
        self._domain_ids = node_ids
        param_file = path("nudgingparamfile")
        if not param_file.is_file():
            raise FileNotFoundError(f"nudgingParamFile {param_file} (read_nudging_param_file)")
        # temporalPersistence (and the keys it reads), checked by namelist.map_hydro_nlist
        self.persist = bool(nl["temporalpersistence"])
        dims = {}
        with netCDF4.Dataset(str(param_file)) as ds:
            if "stationIdInd" not in ds.dimensions:
                raise ValueError(f"{param_file.name} has no dimension stationIdInd")
            m = len(ds.dimensions["stationIdInd"])
            got = {}
            for name in ("stationId", "R", "G", "tau"):
                if name not in ds.variables:
                    raise FileNotFoundError(f"{param_file.name} has no variable {name}")
                v = ds.variables[name]
                v.set_auto_maskandscale(False)
                got[name] = np.asarray(v[...])
            if self.persist:
                # init_stream_nudging :442-465: get_netcdf_dim gives 0 for a missing
                # dimension, and then (or with threshCatInd != threshInd + 1)
                # temporalPersistence is turned off
                dims = {k: len(ds.dimensions[k]) if k in ds.dimensions else 0
                        for k in ("monthInd", "threshInd", "threshCatInd")}
                if 0 in dims.values() or dims["threshInd"] + 1 != dims["threshCatInd"]:
                    import warnings

                    warnings.warn(f"{param_file.name}: monthInd {dims['monthInd']}, threshInd "
                                  f"{dims['threshInd']}, threshCatInd {dims['threshCatInd']}: "
                                  "WRF-Hydro turns temporalPersistence off", RuntimeWarning,
                                  stacklevel=2)
                    self.persist = False
                else:
                    # read_nudging_param_file: qThresh(threshInd, monthInd, stationIdInd)
                    # and expCoeff(threshCatInd, ...), fatal if absent
                    for name, n3 in (("qThresh", dims["threshInd"]),
                                     ("expCoeff", dims["threshCatInd"])):
                        if name not in ds.variables:
                            raise FileNotFoundError(f"{param_file.name} has no variable {name} "
                                                    "(get_3d_netcdf_real: fatal)")
                        v = ds.variables[name]
                        v.set_auto_maskandscale(False)
                        a = np.asarray(v[...], F)
                        if a.shape != (m, dims["monthInd"], n3):
                            raise ValueError(f"{param_file.name} {name} is {a.shape}, not "
                                             f"(stationIdInd, monthInd, {n3}) = "
                                             f"{(m, dims['monthInd'], n3)}")
                        got[name] = a
        raw_ids = _raw_ids(got["stationId"], m)
        pid = _ids(got["stationId"], m)
        keep = [i for i in range(m) if pid[i] in node_ids]          # whichInLoop2
        self.ids = [pid[i] for i in keep]
        self.raw_ids = [raw_ids[i] for i in keep]       # as WRF-Hydro writes them back
        self.R = got["R"].reshape(-1).astype(F)[keep]
        self.G = got["G"].reshape(-1).astype(F)[keep]
        self.tau = got["tau"].reshape(-1).astype(F)[keep]
        if self.persist:
            self.n_month, self.n_thresh = dims["monthInd"], dims["threshInd"]
            self.qthresh = np.ascontiguousarray(got["qThresh"][keep])
            self.expcoeff = np.ascontiguousarray(got["expCoeff"][keep])
            self.n_last = int(nl["nlastobs"])
            self.persist_bias = bool(nl["persistbias"])
            self.bias_before_t0 = bool(nl["biaswindowbeforet0"])
            self.min_pairs = int(nl["minnumpairsbiaspersist"])
            max_age = int(nl["maxagepairsbiaspersist"])
            # read_rt_nlst :722: the conditional default
            self.max_age = -self.n_last if max_age == -99999 else max_age
            self.inv_dist = bool(nl["invdisttimeweightbias"])
            self.no_const_interf = bool(nl["noconstinterfbias"])
            self.last_obs_file = str(nl["nudginglastobsfile"]).strip()
            self.base = base
            # nudge_term_link's whGageId (the first gauge on a reach) and whPrstParams
            # (the first parameter row with the gauge's id)
            self.prm = [self.ids.index(i) for i in self.ids]
        # obs_static_to_struct: each gauge's reach (the first reach with its id)
        self.cell = [node_link[node_ids.index(i)] for i in self.ids]
        chanlen = np.asarray(reaches["chanlen"], F)
        spatial = any(self.R[g] >= F(chanlen[self.cell[g] - 1] / F(2.0))
                      for g in range(len(self.ids)))
        self.affected = []
        if spatial:
            up, down = self._netwk(path("netwkreexfile"), n)
            for g in range(len(self.ids)):
                inds_u, dist_u = [], []
                self._walk(up, self.cell[g], F(0.0), self.R[g], chanlen, inds_u, dist_u)
                inds_d, dist_d = [], []
                self._walk(down, self.cell[g], F(0.0), self.R[g], chanlen, inds_d, dist_d)
                cells = [self.cell[g]] + inds_u + inds_d
                dist = np.asarray([0.0] + [-d for d in dist_u] + dist_d, F)
                r2 = F(self.R[g] * self.R[g])
                d2 = (dist * dist).astype(F)
                ws = ((r2 - d2) / (r2 + d2)).astype(F)
                self.affected.append((cells, ws))
        else:
            self.affected = [([self.cell[g]], np.ones(1, F)) for g in range(len(self.ids))]
        self.slice_path = path("timeslicepath")
        max_tau = float(np.max(self.tau)) if len(self.tau) else 0.0
        if not len(self.tau):
            raise ValueError("nudgingParamFile names none of Route_Link's gauges: WRF-Hydro "
                             "takes maxval of an empty tau")
        self.lead = math.ceil(F(F(max_tau) / F(RESOLUTION)))
        self.nobs = 2 * self.lead + math.ceil(F(F(int(dt)) / F(60.0 * RESOLUTION))) + 1
        self.slots = [dict(time="", update="none", obs=None) for _ in range(self.nobs)]
        d = cp.asarray
        self.d_gaged = d(self.gaged)
        self.nudge = cp.zeros(n, cp.float32)          # RT_DOMAIN%nudge
        self._csr = None
        self.lsm_time = None
        self.started = False
        if self.persist:
            ng, nlast = len(self.ids), self.n_last
            gauge_of = np.full(n, -1, np.int32)        # whGageId: the first gauge on the reach
            for g in range(ng - 1, -1, -1):
                gauge_of[self.cell[g] - 1] = g
            self.d_gauge_of = d(gauge_of)
            self.d_cell = d(np.asarray(self.cell, np.int32) - 1)
            self.d_prm = d(np.asarray(self.prm, np.int32))
            self.d_qthresh = d(self.qthresh.reshape(-1))
            self.d_expcoeff = d(self.expcoeff.reshape(-1))
            # obsStaticStr's lastObs window, [gauge][time], oldest first
            self.last_time = cp.full(ng * nlast, MISSING, cp.int32)
            self.last_q = cp.full(ng * nlast, F(-9999), cp.float32)
            self.last_mq = cp.full(ng * nlast, F(-9999), cp.float32)
            self.last_qc = cp.zeros(ng * nlast, cp.float32)
            self.t0 = cp.zeros(n, cp.float32)          # t0Discharge
            self.got_t0 = False
            self._err = cp.zeros(1, cp.int32)
            self._gcsr = None

    # -- static network ----------------------------------------------------
    @staticmethod
    def _netwk(path, n):
        import netCDF4

        if not Path(path).is_file():
            raise FileNotFoundError(f"netwkReExFile {path} (read_network_reexpression: a gauge's "
                                    "R reaches half its reach, so nudging is spatial)")
        with netCDF4.Dataset(str(path)) as ds:
            out = {}
            for name in ("upGo", "upStart", "upEnd", "downGo", "downStart", "downEnd"):
                if name not in ds.variables:
                    raise FileNotFoundError(f"{Path(path).name} has no variable {name}")
                v = ds.variables[name]
                v.set_auto_maskandscale(False)
                out[name] = np.asarray(v[...]).reshape(-1).astype(np.int64)
        for name in ("upStart", "upEnd", "downStart", "downEnd"):
            if len(out[name]) != n:
                raise ValueError(f"{Path(path).name} {name} has {len(out[name])} entries for "
                                 f"{n} reaches")
        return ((out["upGo"], out["upStart"], out["upEnd"]),
                (out["downGo"], out["downStart"], out["downEnd"]))

    def _walk(self, direction, start, start_dist, radius, chanlen, inds, dists):
        """distance_along_channel (module_stream_nudging.F90 :1860-1947), depth first."""
        go_, s, e = direction
        if e[start - 1] == 0:
            return
        for gg in range(int(e[start - 1] - s[start - 1]) + 1):
            go = int(go_[s[start - 1] - 1 + gg])
            new = F(F(chanlen[start - 1] + chanlen[go - 1]) / F(2.0))
            if F(start_dist + new) > radius:
                return
            inds.append(go)
            dists.append(F(start_dist + new))
            if len(inds) >= 10001:
                raise ValueError("distance_along_channel: hardwired 10000 variable size exceeded")
            self._walk(direction, go, F(start_dist + new), radius, chanlen, inds, dists)

    # -- the observation window ----------------------------------------------
    def _read(self, slot):
        import netCDF4

        name = self.slice_path / f"{slot['time']}.{RESOLUTION:02d}min.usgsTimeSlice.ncdf"
        if not name.is_file():
            slot["update"] = "no file"
            return
        try:
            with netCDF4.Dataset(str(name)) as ds:
                ng = len(ds.dimensions["stationIdInd"]) if "stationIdInd" in ds.dimensions else 0
                if ng == 0:
                    slot["update"] = "no file"
                    return
                center = str(ds.getncattr("sliceCenterTimeUTC"))
                update = str(ds.getncattr("fileUpdateTimeUTC"))
                reso = str(ds.getncattr("sliceTimeResolutionMinutes"))
                got = {}
                for v in ("stationId", "time", "discharge", "discharge_quality"):
                    var = ds.variables[v]
                    var.set_auto_maskandscale(False)
                    got[v] = np.asarray(var[...])
        except (KeyError, AttributeError, OSError):
            slot["update"] = "no file"        # readTimesliceErrFatal = .false.
            return
        if center[:19] != slot["time"]:
            raise RuntimeError("timeslice_file_to_struct: file time does not match structure")
        if reso[:2] != f"{RESOLUTION:02d}":
            raise RuntimeError("timeslice_file_to_struct: model and file timeslice resolution "
                               "do not match.")
        slot["update"] = update[:19]
        ids = _ids(got["stationId"], ng)
        times = [t.replace("\0", " ")[:19] for t in _ids_19(got["time"], ng)]
        q = got["discharge"].reshape(-1).astype(F)
        qc = (got["discharge_quality"].reshape(-1).astype(np.int16).astype(F) / F(100.0)).astype(F)
        qc = np.where((qc < 0) | (qc > 1), F(0), qc)                 # sanityQcDischarge
        qc = np.where(q <= F(0.0), F(0), qc)
        qc = np.where(q >= F(90000.0), F(0), qc).astype(F)
        gauges = set(self._domain_ids)
        obs = []
        for o in range(ng):
            if ids[o] not in gauges:
                continue                       # filterObsToDom
            if ids[o] not in self.ids:
                raise RuntimeError("obs_static_to_struct: logical clash with filterObsToDom (a "
                                   f"Route_Link gauge {ids[o].strip()} has an observation but "
                                   "no nudging parameters)")
            obs.append((self.ids.index(ids[o]), times[o], F(q[o]), F(qc[o])))
        slot["obs"] = obs

    def setup(self, olddate: datetime) -> None:
        """setup_stream_nudging(0) for a step starting at ``olddate``."""
        import cupy as cp

        self.lsm_time = olddate
        obs_hydro = round_resolution_minute(olddate)
        times = [_stamp(obs_hydro + timedelta(seconds=(tt - self.lead) * 60 * RESOLUTION))
                 for tt in range(self.nobs)]
        S = self.slots
        if all(s["time"] == "" for s in S):
            for s, t in zip(S, times):
                s["time"] = t
        old = int((_parse(S[0]["time"]) - _parse(times[0])).total_seconds())
        shift = 0 if old == 0 else min(abs(int(old / RESOLUTION / 60)), self.nobs)
        if 0 < shift < self.nobs:
            for tt in range(self.nobs - shift):
                S[tt] = dict(S[tt + shift])
        if shift > 0:
            for tt in range(self.nobs - shift, self.nobs):
                S[tt] = dict(time=times[tt], update="none", obs=None)
        for tt in range(self.nobs):
            if S[tt]["update"].strip() == "none":
                S[tt] = dict(time=times[tt], update="none", obs=None)
                self._read(S[tt])
        # each reach's contributions in nudge_term_link's order
        per = [[] for _ in range(self.n)]
        for s in S:
            if not s["obs"]:
                continue
            for g, otime, q, qc in s["obs"]:
                cells, ws = self.affected[g]
                sec = int((_parse(otime) - olddate).total_seconds())
                seen = set()
                for c, w in zip(cells, ws):
                    if c in seen:
                        continue          # whUniLoop: the first match
                    seen.add(c)
                    per[c - 1].append((self.cell[g] - 1, q, qc, self.G[g], self.tau[g], sec, w))
        start = np.cumsum([0] + [len(p) for p in per]).astype(np.int32)
        flat = [e for p in per for e in p] or [(0, F(0), F(0), F(0), F(0), 0, F(0))]
        cols = list(zip(*flat))
        d = cp.asarray
        self._csr = (d(start), d(np.asarray(cols[0], np.int32)), d(np.asarray(cols[1], F)),
                     d(np.asarray(cols[2], F)), d(np.asarray(cols[3], F)),
                     d(np.asarray(cols[4], F)), d(np.asarray(cols[5], np.int32)),
                     d(np.asarray(cols[6], F)))
        if self.persist:
            # each gauge's observations in the window, in nudge_term_link's order
            # (time slot, then observation), for the lastObs update
            mine = [[] for _ in self.ids]
            for s in S:
                for g, otime, q, qc in (s["obs"] or ()):
                    mine[g].append((_seconds(otime), q, qc))
            gstart = np.cumsum([0] + [len(m) for m in mine]).astype(np.int32)
            gflat = [e for m in mine for e in m] or [(0, F(0), F(0))]
            gcols = list(zip(*gflat))
            self._gcsr = (d(gstart), d(np.asarray(gcols[0], np.int32)),
                          d(np.asarray(gcols[1], F)), d(np.asarray(gcols[2], F)))

    # -- temporal persistence: the lastObs window ------------------------------
    def start(self, olddate: datetime) -> None:
        """init_stream_nudging's step 4 at the routing's start (nlst%olddate):
        the lastObs window from ``nudgingLastObsFile`` or, when that is empty,
        ``nudgingLastObs.<olddate>.nc`` (relative to the namelist), when the
        file exists and has stations; its ``nudge`` (or zeros) becomes the
        reaches' last nudges.  Without the file every gauge starts empty."""
        self.started = True
        self.init_time = olddate               # initTime = nlst%startdate
        if not self.persist:
            return
        name = self.last_obs_file or f"nudgingLastObs.{_stamp(olddate)}.nc"
        path = Path(name) if Path(name).is_absolute() else self.base / name
        if not path.is_file():                 # find_nudging_last_obs_file
            return
        got = read_last_obs(path, n_last=self.n_last, nlinks=self.n)
        if got is None:                        # stationIdInd = 0: nothing read
            return
        import cupy as cp

        ids, t, q, mq, qc, nudge = got
        ng, nlast = len(self.ids), self.n_last
        T = np.full((ng, nlast), MISSING, np.int32)
        Q = np.full((ng, nlast), F(-9999), F)
        MQ = np.full((ng, nlast), F(-9999), F)
        QC = np.zeros((ng, nlast), F)
        for g, gid in enumerate(self.raw_ids):  # obs_static_to_struct: the first match
            if gid in ids:
                j = ids.index(gid)
                T[g], Q[g], MQ[g], QC[g] = t[j], q[j], mq[j], qc[j]
        self.last_time[...] = cp.asarray(T.reshape(-1))
        self.last_q[...] = cp.asarray(Q.reshape(-1))
        self.last_mq[...] = cp.asarray(MQ.reshape(-1))
        self.last_qc[...] = cp.asarray(QC.reshape(-1))
        self.nudge[...] = cp.asarray(nudge)

    def last_obs(self):
        """The lastObs window on the host: ids, times (seconds after EPOCH, or
        MISSING), discharge, model discharge, quality, each [gauge][time]."""
        ng, nlast = len(self.ids), self.n_last
        return (self.raw_ids, self.last_time.get().reshape(ng, nlast),
                self.last_q.get().reshape(ng, nlast), self.last_mq.get().reshape(ng, nlast),
                self.last_qc.get().reshape(ng, nlast))

    def write_last_obs(self, directory: Path, model_time: datetime) -> Path | None:
        """output_nudging_last_obs from HYDRO_rst_out: ``nudgingLastObs.<time>.nc``."""
        if not self.persist:
            return None
        ids, t, q, mq, qc = self.last_obs()
        path = Path(directory) / f"nudgingLastObs.{_stamp(model_time)}.nc"
        write_last_obs(path, ids=ids, times=t, discharge=q, model_discharge=mq, quality=qc,
                       nudge=self.nudge.get(), model_time=model_time)
        return path

    def fingerprint(self) -> str:
        """A digest of the static nudging set-up (gauges, parameters, affected
        reaches and weights), which a resumed run must share."""
        import hashlib

        h = hashlib.sha256()
        h.update("|".join(self.ids).encode())
        for a in (self.R, self.G, self.tau, np.asarray(self.cell, np.int64)):
            h.update(np.ascontiguousarray(a).tobytes())
        for cells, ws in self.affected:
            h.update(np.asarray(cells, np.int64).tobytes())
            h.update(np.ascontiguousarray(ws, F).tobytes())
        if self.persist:
            h.update(repr((self.n_last, self.persist_bias, self.bias_before_t0, self.min_pairs,
                           self.max_age, self.inv_dist, self.no_const_interf)).encode())
            h.update(self.qthresh.tobytes())
            h.update(self.expcoeff.tobytes())
        return h.hexdigest()

    def persistence_arrays(self) -> dict:
        """The persistence state a woof checkpoint carries (live device arrays)."""
        if not self.persist:
            return {}
        return dict(nudging_last_time=self.last_time, nudging_last_q=self.last_q,
                    nudging_last_mq=self.last_mq, nudging_last_qc=self.last_qc,
                    nudging_t0=self.t0)

    def state(self) -> dict:
        """The observation window a woof checkpoint carries (JSON), so that a
        resumed run reads no timeslice the straight run had not, and none again;
        with persistence also whether t0Discharge is taken and initTime."""
        out = dict(slots=[dict(time=s["time"], update=s["update"],
                               obs=None if s["obs"] is None else
                               [[int(g), t, float(q), float(qc)] for g, t, q, qc in s["obs"]])
                          for s in self.slots])
        if self.persist:
            out.update(got_t0=bool(self.got_t0), started=bool(self.started),
                       init_time=_stamp(self.init_time) if self.started else None)
        return out

    def restore_state(self, state) -> None:
        if state is None or len(state.get("slots", [])) != self.nobs:
            raise ValueError("the checkpoint's nudging window does not fit this run's")
        if self.persist and "got_t0" not in state:
            raise ValueError("the checkpoint's nudging state has no temporal persistence "
                             "(temporalPersistence differs)")
        self.slots = [dict(time=s["time"], update=s["update"],
                           obs=None if s["obs"] is None else
                           [(int(g), t, F(q), F(qc)) for g, t, q, qc in s["obs"]])
                      for s in state["slots"]]
        if self.persist:
            self.got_t0 = bool(state["got_t0"])
            self.started = bool(state["started"])
            if state["init_time"] is not None:
                self.init_time = _parse(state["init_time"])

    def nudge_all(self, *, qlink1, qlink2, hydro_adv, dtrt_ch=None) -> None:
        """nudge_term_all after a substep's commit (QLINK(:,1) = QLINK(:,2));
        ``dtrt_ch`` is nlst%dtrt_ch (the bias's inverse time weights)."""
        import cupy as cp

        g = ((self.n + _TPB - 1) // _TPB,)
        if not self.persist:
            _k("ng_term")(g, (_TPB,), (*self._csr, qlink1, qlink2, self.nudge,
                                       np.int32(hydro_adv), np.int32(self.n)))
            _k("ng_copy")(g, (_TPB,), (qlink2, qlink1, np.int32(self.n)))
            return
        if not self.got_t0:                    # t0Discharge = discharge(:,1), once
            cp.copyto(self.t0, qlink1[:self.n])
            self.got_t0 = True
        ng = len(self.ids)
        lsm = _seconds(_stamp(self.lsm_time))
        init = _seconds(_stamp(self.init_time))
        month = self.lsm_time + timedelta(seconds=int(hydro_adv))
        if month.month > self.n_month:
            raise RuntimeError(f"nudge_term_link: flow month {month.month} beyond the "
                               f"nudgingParamFile's {self.n_month} months (WRF-Hydro reads "
                               "qThresh/expCoeff out of bounds)")
        self._err.fill(0)
        _k("ng_lastobs")(((ng + _TPB - 1) // _TPB,), (_TPB,), (
            *self._gcsr, self.d_cell, qlink1, self.last_time, self.last_q, self.last_mq,
            self.last_qc, np.int32(lsm), np.int32(hydro_adv), np.int32(self.n_last),
            np.int32(ng)))
        _k("ng_term_prst")(g, (_TPB,), (
            *self._csr, qlink1, qlink2, self.nudge, np.int32(hydro_adv), np.int32(self.n),
            self.d_gauge_of, self.d_prm, self.last_time, self.last_q, self.last_mq,
            self.last_qc, self.d_qthresh, self.d_expcoeff, self.t0, np.int32(self.n_last),
            np.int32(self.n_month), np.int32(self.n_thresh), np.int32(month.month),
            np.int32(lsm), np.int32(init), np.int32(self.persist_bias),
            np.int32(self.bias_before_t0), np.int32(self.min_pairs), np.int32(self.max_age),
            np.int32(self.inv_dist), np.int32(self.no_const_interf),
            np.float32(dtrt_ch if dtrt_ch is not None else 0.0), self._err))
        code = int(self._err.get()[0])
        if code:
            why = {1: "negative prstDtErrInt: last obs in future",
                   2: "negative prstDtErrInt: still default value=-9999*60"}
            raise RuntimeError("WRF-Hydro stopped (nudge_term_link): "
                               + "; ".join(t for b, t in why.items() if code & b))
        _k("ng_copy")(g, (_TPB,), (qlink2, qlink1, np.int32(self.n)))


def _ids_19(raw, n):
    a = np.asarray(raw)
    if a.dtype.kind == "S" and a.ndim == 2:
        return [b"".join(r).decode("ascii", "replace") for r in a.reshape(n, -1)]
    return [(v.decode("ascii", "replace") if isinstance(v, bytes) else str(v))
            for v in a.reshape(-1)]


def _raw_ids(raw, n):
    """CHARACTER(15) station ids as read, NULs kept (what WRF-Hydro writes back)."""
    a = np.asarray(raw)
    if a.dtype.kind == "S" and a.ndim == 2:
        rows = [b"".join(r).decode("latin-1") for r in a.reshape(n, -1)]
    else:
        rows = [(v.decode("latin-1") if isinstance(v, bytes) else str(v))
                for v in a.reshape(-1)]
    return [r[:15].ljust(15) for r in rows]


def _seconds(stamp: str) -> int:
    """A YYYY-mm-dd_HH:MM:SS time as seconds after EPOCH (int32)."""
    sec = int((_parse(stamp) - EPOCH).total_seconds())
    if not -2 ** 31 <= sec < MISSING:
        raise ValueError(f"time {stamp} is outside the lastObs clock's int32 range")
    return sec


def read_last_obs(path, *, n_last, nlinks):
    """read_nudging_last_obs_soa: (ids, times, discharge, model discharge,
    quality, nudge) for a file with stations, None for one with none.  The
    quality is discharge_quality * 0.01 in REAL; a file without ``nudge``
    gives zeros."""
    import netCDF4

    path = Path(path)
    with netCDF4.Dataset(str(path)) as ds:
        if "stationIdInd" not in ds.dimensions:
            return None                          # get_netcdf_dim: 0
        ns = len(ds.dimensions["stationIdInd"])
        if ns == 0:
            return None
        nt = len(ds.dimensions["timeInd"]) if "timeInd" in ds.dimensions else None
        if nt != n_last:
            raise ValueError(f"{path.name} has timeInd {nt}; WRF-Hydro reads it into "
                             f"nLastObs = {n_last} times (nf90_get_var of a different shape)")
        got = {}
        for name in ("stationId", "time", "discharge", "model_discharge", "discharge_quality"):
            if name not in ds.variables:
                raise ValueError(f"{path.name} has no variable {name} (read_nudging_last_obs_soa "
                                 "ignores the error and keeps undefined values)")
            v = ds.variables[name]
            v.set_auto_maskandscale(False)
            got[name] = np.asarray(v[...])
        nudge = np.zeros(nlinks, F)
        if "nudge" in ds.variables:
            v = ds.variables["nudge"]
            v.set_auto_maskandscale(False)
            a = np.asarray(v[...], F).reshape(-1)
            if a.shape != (nlinks,):
                raise ValueError(f"{path.name} nudge has {a.size} values for {nlinks} reaches")
            nudge = a
    ids = _raw_ids(got["stationId"], ns)
    raw_t = np.asarray(got["time"])
    if raw_t.dtype.kind != "S" or raw_t.shape != (ns, n_last, 19):
        raise ValueError(f"{path.name} time is not char (stationIdInd, timeInd, 19)")
    times = np.empty((ns, n_last), np.int32)
    for i in range(ns):
        for t in range(n_last):
            stamp = b"".join(raw_t[i, t]).decode("latin-1")
            times[i, t] = MISSING if stamp == MISSING_TIME else _seconds(stamp)
    q = got["discharge"].astype(F).reshape(ns, n_last)
    mq = got["model_discharge"].astype(F).reshape(ns, n_last)
    qc = (got["discharge_quality"].astype(np.int16).reshape(ns, n_last).astype(F)
          * F(0.01)).astype(F)
    if np.any((times == MISSING) & (qc != 0)):
        raise ValueError(f"{path.name}: a missing time ({MISSING_TIME}) with a non-zero "
                         "quality; WRF-Hydro would take its time difference to a non-date")
    return ids, times, q, mq, qc, nudge


def write_last_obs(path, *, ids, times, discharge, model_discharge, quality, nudge, model_time):
    """write_nudging_last_obs_soa: a classic NetCDF file (nf90_create with
    nf90_clobber; the deflate calls fail there and are ignored)."""
    import netCDF4

    from woof.io.netcdf_serialization import NETCDF4_IO_LOCK

    ns, nt = np.asarray(times).shape
    stamps = [[MISSING_TIME if int(s) == MISSING else _stamp(EPOCH + timedelta(seconds=int(s)))
               for s in row] for row in np.asarray(times)]

    def nint100(x):                              # nint(100*q, kind=2): halves away from zero
        y = (np.float32(100) * np.asarray(x, F)).astype(F)
        return (np.sign(y) * np.floor(np.abs(y) + F(0.5))).astype(np.int16)

    with NETCDF4_IO_LOCK, netCDF4.Dataset(str(path), "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("timeStrLen", 19)
        ds.createDimension("timeInd", nt)
        ds.createDimension("stationIdStrLen", 15)
        ds.createDimension("stationIdInd", None)
        ds.createDimension("feature_id", len(nudge))
        v = ds.createVariable("stationId", "S1", ("stationIdInd", "stationIdStrLen"))
        v.long_name = "USGS station identifer of length 15"
        v = ds.createVariable("time", "S1", ("stationIdInd", "timeInd", "timeStrLen"))
        v.units = "UTC"
        v.long_name = "YYYY-mm-dd_HH:MM:SS UTC"
        v = ds.createVariable("discharge", "f4", ("stationIdInd", "timeInd"))
        v.units = "m^3/s"
        v.long_name = "Discharge.cubic_meters_per_second"
        v = ds.createVariable("model_discharge", "f4", ("stationIdInd", "timeInd"))
        v.units = "m^3/s"
        v.long_name = "modelDischarge.cubic_meters_per_second"
        v = ds.createVariable("discharge_quality", "i2", ("stationIdInd", "timeInd"))
        v.units = "-"
        v.long_name = "Discharge quality 0 to 100 to be scaled by 100."
        v = ds.createVariable("nudge", "f4", ("feature_id",))
        v.units = "m3 s-1"
        v.long_name = "Amount of stream flow alteration"
        ds.modelTimeAtOutput = _stamp(model_time)
        for name in ds.variables:
            ds.variables[name].set_auto_maskandscale(False)
        if ns:
            ds.variables["stationId"][:] = np.array(
                [[c.encode("latin-1") for c in i] for i in ids], "S1")
            ds.variables["time"][:] = np.array(
                [[[c.encode() for c in t] for t in row] for row in stamps], "S1")
        ds.variables["discharge"][:] = np.asarray(discharge, F)
        ds.variables["model_discharge"][:] = np.asarray(model_discharge, F)
        ds.variables["discharge_quality"][:] = nint100(quality)
        ds.variables["nudge"][:] = np.asarray(nudge, F)
