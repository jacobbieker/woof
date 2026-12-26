# WOOF-OPTIN: wrf-hydro
"""WRF 4.8.1's channel diversions (``diversions_file``), on Route_Link reaches.

hydro/Routing/Diversions/module_diversions.F90 and
module_diversions_timeslice.F90 of WRF 4.8.1's hydro/ (WRF-Hydro v5.4.0;
WRF 4.7.1 has neither):

* :class:`Diversions` is ``init_diversions``, which HYDRO_ini calls with
  ``diversions_file`` and the nudging ``timeSlicePath`` (NUDGING_nlist's,
  or its default ``./nudgingTimeSliceObs/`` in a build without nudging),
  both relative to the namelist here.  The file's ``diversion`` dimension
  and eleven variables (Diversion_Name, DivType, FromType, ToType, DA_Src,
  DA_Dest, DivFrom, DivTo, DivCap, DivFrac, Lookback) are looked up; a
  missing dimension stops WRF-Hydro, a missing variable leaves diversions
  off.  With diversions present, ``<timeSlicePath>/*.15min.usgsTimeSlice.ncdf``
  is listed once (glob's sorted order; none leaves diversions off), and
  each diversion's source and destination gauges take the discharge of the
  newest listed file that has the gauge with a discharge >= 0
  (``get_flow_for_gage``; NaN when none does or the gauge's first four
  characters are ``None``).  These flows are fixed for the run.
* WRF reads the gauge names with ``nf90_get_var(..., start=(/i/),
  count=(/15/))`` on a (diversion, string length) character variable, which
  netCDF-Fortran applies to the string dimension: diversion ``i`` gets
  characters ``i .. i+14`` of the *first* diversion's name, and when they
  run past the string length the read fails and every diversion is turned
  off.  This port reads them the same way, and warns.
* :meth:`Diversions.tables` is ``calculate_diversion`` per reach, solved
  once: on a reach that is a type 3 diversion's source, the destination
  gauge's flow (or, when that is NaN, ``DivFrac`` times the reach's upstream
  inflow, with -1 read as 0) is taken off the upstream inflows (floored at
  0); on a type 3 diversion's destination reach with a flow, that flow
  replaces the upstream inflows (``channel.cu``).  Other types are skipped,
  as WRF prints.  The later diversion of the file wins on a reach.
  drive_CHANNEL_RSL calls it only for Muskingum-Cunge (channel_option 2).
"""

from __future__ import annotations

import glob as _glob
import warnings
from pathlib import Path

import numpy as np

F = np.float32
VARIABLES = ("Diversion_Name", "DivType", "FromType", "ToType", "DA_Src", "DA_Dest",
             "DivFrom", "DivTo", "DivCap", "DivFrac", "Lookback")
#: calculate_diversion's kinds of source term per reach
NONE, FLOW, FRACTION = 0, 1, 2


class Diversions:
    def __init__(self, diversions_file, *, timeslice_path, base, linkid):
        self.active = False
        self.rows = []
        self.linkid = np.asarray(linkid, np.int64).reshape(-1)
        name = str(diversions_file).strip()
        if not name:
            return
        self.path = Path(name) if Path(name).is_absolute() else Path(base) / name
        self._read(Path(base), str(timeslice_path))

    def _off(self, why):
        warnings.warn(f"diversions_file {self.path.name}: {why}; WRF-Hydro turns diversions "
                      "off", RuntimeWarning, stacklevel=3)

    def _read(self, base, timeslice_path):
        import netCDF4

        try:
            ds = netCDF4.Dataset(str(self.path))
        except OSError as exc:
            raise RuntimeError(f"WRF-Hydro stopped: Could not open diversions file: "
                               f"{self.path}") from exc
        with ds:
            ds.set_auto_maskandscale(False)
            if "diversion" not in ds.dimensions:
                raise RuntimeError(f"WRF-Hydro stopped: Error reading diversions file: "
                                   f"{self.path} (no dimension diversion)")
            ndivs = len(ds.dimensions["diversion"])
            missing = [v for v in VARIABLES if v not in ds.variables]
            if missing:
                self._off(f"no variable(s) {missing}")
                return
            if ndivs == 0:
                return
            files = self._timeslices(base, timeslice_path)
            if not files:
                self._off(f"no {timeslice_path}*.15min.usgsTimeSlice.ncdf timeslice files")
                return
            self.files = files
            rows = []
            for i in range(1, ndivs + 1):
                row, ok = {}, True
                for key, var in (("da_src", "DA_Src"), ("da_dest", "DA_Dest")):
                    got = _get_text(ds.variables[var], i)
                    if got is None:
                        ok = False
                        continue
                    if i > 1:
                        warnings.warn(
                            f"diversion {i}: {var} read as characters {i}..{i + 14} of "
                            f"diversion 1's ({got!r}), as WRF-Hydro's nf90_get_var start=(/i/) "
                            "does", RuntimeWarning, stacklevel=2)
                    row[key] = got
                    flow = self.flow_for_gage(got)
                    row["flow_src" if key == "da_src" else "flow_dest"] = flow
                for key, var, kind in (("type_div", "DivType", np.int8),
                                       ("type_src", "FromType", np.int8),
                                       ("type_dest", "ToType", np.int8),
                                       ("id_src", "DivFrom", np.int64),
                                       ("id_dest", "DivTo", np.int64),
                                       ("capacity", "DivCap", F), ("fraction", "DivFrac", F),
                                       ("lookback", "Lookback", np.int16)):
                    got = _get_number(ds.variables[var], i, kind)
                    if got is None:
                        ok = False
                    row[key] = got
                if not ok:
                    self._off(f"diversion {i} could not be read")
                    return
                rows.append(row)
        self.rows = rows
        self.active = True

    @staticmethod
    def _timeslices(base, timeslice_path):
        """init_timeslices: trim(adjustl(path)) // '/' // the pattern, glob's order."""
        root = timeslice_path.strip()
        pattern = root + "/" + "*.15min.usgsTimeSlice.ncdf"
        full = pattern if Path(root).is_absolute() else str(base / pattern)
        return sorted(_glob.glob(full))

    def flow_for_gage(self, gage: str) -> np.float32:
        """get_flow_for_gage: the newest listed timeslice holding the gauge with
        a discharge >= 0 gives it; NaN otherwise."""
        import netCDF4

        gage = gage[:15]
        if gage[:4] == "None":
            return F(np.nan)
        for name in reversed(self.files):
            try:
                with netCDF4.Dataset(name) as ds:
                    ds.set_auto_maskandscale(False)
                    n = len(ds.dimensions["stationIdInd"])
                    raw = np.asarray(ds.variables["stationId"][...])
                    if raw.dtype.kind != "S" or raw.ndim != 2 or raw.shape[1] < 15:
                        raise KeyError("stationId")
                    ids = [b"".join(r[:15]).decode("latin-1") for r in raw.reshape(n, -1)]
                    if gage not in ids:
                        continue
                    q = F(np.asarray(ds.variables["discharge"][...], F).reshape(-1)[
                        ids.index(gage)])
            except (KeyError, OSError, IndexError) as exc:
                raise RuntimeError("WRF-Hydro stopped: Error occurred reading gage data from "
                                   f"{name}") from exc
            if q >= F(0):
                return q
        warnings.warn(f"diversions: no valid discharge for gauge {gage.strip()!r} in any "
                      "timeslice file (WRF falls back to the fractional diversion)",
                      RuntimeWarning, stacklevel=2)
        return F(np.nan)

    def tables(self):
        """calculate_diversion per reach: (kind, value, destination flow),
        kind NONE/FLOW/FRACTION of the source term, 0 destination for none."""
        n = len(self.linkid)
        kind = np.zeros(n, np.int32)
        value = np.zeros(n, F)
        dest = np.zeros(n, F)
        if not self.active:
            return kind, value, dest
        unsupported = set()
        for k, link in enumerate(self.linkid):
            for r in self.rows:
                if link == r["id_src"]:
                    if r["type_div"] != 3:
                        unsupported.add(int(r["type_div"]))
                    elif not np.isnan(r["flow_dest"]):
                        kind[k], value[k] = FLOW, r["flow_dest"]
                    else:
                        kind[k] = FRACTION
                        value[k] = F(0) if r["fraction"] == F(-1) else r["fraction"]
                if link == r["id_dest"]:
                    if r["type_div"] != 3:
                        unsupported.add(int(r["type_div"]))
                    elif not np.isnan(r["flow_dest"]):
                        dest[k] = r["flow_dest"]
        if unsupported:
            warnings.warn(f"diversions: UNSUPPORTED DIVERSION TYPE {sorted(unsupported)}, "
                          "skipping (only type 3 is applied)", RuntimeWarning, stacklevel=2)
        return kind, value, dest

    def fingerprint(self) -> str:
        import hashlib

        h = hashlib.sha256()
        for a in self.tables():
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def _get_text(var, i):
    """nf90_get_var(ncid, varid, string, start=(/i/), count=(/15/)) on a
    character variable: start and count apply to its string dimension (the
    first in Fortran order), the rest start at 1.  None when the read fails."""
    a = np.asarray(var[...])
    if a.dtype.kind != "S" or a.ndim != 2:
        raise ValueError(f"diversions file {var.name} is {a.dtype}{a.shape}, not a "
                         "(diversion, string length) character variable")
    if i - 1 + 15 > a.shape[1]:
        return None                                  # NC_EEDGE
    return b"".join(a[0, i - 1:i - 1 + 15]).decode("latin-1")


def _get_number(var, i, kind):
    """nf90_get_var(ncid, varid, scalar, start=(/i/)) into ``kind``; None
    when it fails (past the variable's first dimension, or out of range)."""
    a = np.asarray(var[...])
    if a.ndim < 1 or i > a.shape[-1] or a.dtype.kind in "SU":
        return None
    v = a.reshape(-1, a.shape[-1])[0, i - 1] if a.ndim > 1 else a[i - 1]
    if np.dtype(kind).kind == "i":
        info = np.iinfo(kind)
        if not np.isfinite(float(v)) or not info.min <= float(v) <= info.max:
            return None                              # NC_ERANGE
        return kind(int(v)) if float(v) == int(v) else kind(int(np.trunc(float(v))))
    return F(v)
