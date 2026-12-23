# WOOF-OPTIN: wrf-hydro
"""WRF-Hydro's streamflow nudging (``&NUDGING_nlist``) on Route_Link reaches.

WRF-Hydro nudges only in drive_CHANNEL_RSL, so only with UDMP_OPT = 1
(module_channel_routing.F90 :1857, :2004, :2073 in 4.8.1; the same in
4.7.1), in a build with WRF_HYDRO_NUDGING; here the ``&NUDGING_nlist``
group stands for that build.  This is hydro/nudging/module_stream_nudging.F90
and module_nudging_io.F90 on one MPP_LAND process, without temporal
persistence (``temporalPersistence = .false.``; the persistence and bias
branches are refused by name):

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
        pid = _ids(got["stationId"], m)
        keep = [i for i in range(m) if pid[i] in node_ids]          # whichInLoop2
        self.ids = [pid[i] for i in keep]
        self.R = got["R"].reshape(-1).astype(F)[keep]
        self.G = got["G"].reshape(-1).astype(F)[keep]
        self.tau = got["tau"].reshape(-1).astype(F)[keep]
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
        return h.hexdigest()

    def state(self) -> dict:
        """The observation window a woof checkpoint carries (JSON), so that a
        resumed run reads no timeslice the straight run had not, and none again."""
        return dict(slots=[dict(time=s["time"], update=s["update"],
                                obs=None if s["obs"] is None else
                                [[int(g), t, float(q), float(qc)] for g, t, q, qc in s["obs"]])
                           for s in self.slots])

    def restore_state(self, state) -> None:
        if state is None or len(state.get("slots", [])) != self.nobs:
            raise ValueError("the checkpoint's nudging window does not fit this run's")
        self.slots = [dict(time=s["time"], update=s["update"],
                           obs=None if s["obs"] is None else
                           [(int(g), t, F(q), F(qc)) for g, t, q, qc in s["obs"]])
                      for s in state["slots"]]

    def nudge_all(self, *, qlink1, qlink2, hydro_adv) -> None:
        """nudge_term_all after a substep's commit (QLINK(:,1) = QLINK(:,2))."""
        g = ((self.n + _TPB - 1) // _TPB,)
        _k("ng_term")(g, (_TPB,), (*self._csr, qlink1, qlink2, self.nudge, np.int32(hydro_adv),
                                   np.int32(self.n)))
        _k("ng_copy")(g, (_TPB,), (qlink2, qlink1, np.int32(self.n)))


def _ids_19(raw, n):
    a = np.asarray(raw)
    if a.dtype.kind == "S" and a.ndim == 2:
        return [b"".join(r).decode("ascii", "replace") for r in a.reshape(n, -1)]
    return [(v.decode("ascii", "replace") if isinstance(v, bytes) else str(v))
            for v in a.reshape(-1)]
