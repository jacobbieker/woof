"""WRFDA's radar assimilation (``use_radarobs``): the ``ob.radar`` file, Doppler radial velocity, and
hydrometeors and water vapour retrieved from reflectivity (EXPERIMENTAL).

A port of WRFDA 4.8.1's ``da_radar`` (the same code in 4.7.1) for a regional
ARW first guess held as one tile:

* :func:`read_ob_radar` / :func:`write_ob_radar`: the ``ob.radar`` text file
  (``da_read_obs_radar.inc``): radars, each with its position and a list of
  super-observations; a report is a column of levels with height, radial
  velocity and reflectivity, each with a QC flag and an error;
* :func:`radar_obs`: the reports inside the time window and the domain
  (``time_slots(0) <= t < time_slots(num)``), located as every WRFDA
  observation is; an error of 0 or missing becomes 1.0;
* :func:`innovations`: heights to model levels (``da_to_zk`` on the
  interpolated ``xb%h``; outside the column the level is not used),
  ``da_radial_velocity`` (Sun and Crook 1997)::

      Vr = (u x + v y + (w - vt) z) / r
      vt = 5.4 (ps/p)**0.4 qr**0.125 rho**0.125      (qr in g/kg, 0 up to 0.01)

  with ``x``, ``y`` the grid distance times ``ds`` and ``z`` the height above
  the radar, and ``da_check_max_iv_radar`` (``max_error_rv`` errors);
  with ``use_rhv`` (``use_radar_rhv``, ``radar_rhv_opt = 1``) each reflectivity
  becomes rain, snow and graupel mixing ratios (Gao and Stensrud 2012):
  the background's temperature splits ``Z = 10**(dBZ/10)`` between them and
  ``q = (part Z / c)**(1/1.75) / rho``, with ``c`` 3.63e9 rain, 4.26e11 wet
  snow, 9.80e8 dry snow and 4.33e10 graupel; no max-error check applies to them;
  with ``use_rqv`` (``use_radar_rqv``) an echo of ``saturated_rf`` dBZ or
  more above the cloud base observes humidity: saturation, or ``rqv_rh`` percent of
  it for the weaker echoes, and only where the background is drier; with
  ``null_echo`` an echo-free level above it where the background has 20 dBZ or more
  observes 95 % (over ice 85 %), and only where the background is moister.  The
  cloud base is ``125 (T - Td)`` m above the ground from the 2 m fields, at
  least 500 m and at most 3000 m above sea level (``cloud_base = "surface"``,
  ``cloudbase_calc_opt = 1``), or from the lowest level, at least the domain's
  mean, above the antenna (``"level1"``, 2);
* :class:`RadarTerm`: ``da_transform_xtoy_radar`` and its adjoint.  ``p``,
  ``rho`` and ``ps`` are not perturbed; the rain increment enters ``vt`` only
  with hydrometeor control variables (``cloud_cv_options`` 2 or 3) and the
  vertical velocity only where the caller's increment has one (4D-Var): WRFDA's
  3D-Var gives ``w`` an increment with ``cloud_cv_options = 1`` alone.  The
  retrieved hydrometeors are observations of ``qrn``, ``qsn`` and ``qgr``
  themselves and need those control variables; the retrieved humidity's is
  ``q' + q dln(qs)/dT T'`` at the analysis-time background.

FGAT reads ``ob01.radar`` .. ``obNN.radar``, one per slot, each against its own
first guess, with ``H'`` linearised about it (``iv%radar%model_*``).

Seven upstream faults are corrected by default and kept, word for word, in exact
mode (``GPUWM_WRF_EXACT=1``):

* the surface pressure in ``vt`` is interpolated with the weights of the
  ``(i+1, j)`` and ``(i, j+1)`` corners exchanged
  (``da_get_innov_vector_radar.inc:401-403``);
* the adjoint of ``vt`` converts the rain increment's kg/kg to g/kg with
  ``0.001`` where the transpose of the forward ``1000`` is ``1000``
  (``da_radial_velocity_adj.inc:40``), so the gradient's rain part is a million times
  too small and the minimisation leaves rain out of the radial velocity's fit;
* with ``radar_non_precip_opt = 0`` ("off") WRFDA still retrieves from an
  echo-free level (-999.99), which assimilates zero rain, snow and graupel
  there; by default such a level is not used;
* at exactly 0 degrees C WRFDA retrieves dry snow from a reflectivity whose
  snow part is all wet, which is zero snow;
* the 2 m fields, terrain and lowest level under the cloud base are interpolated with
  the same exchanged corner weights as the surface pressure;
* in FGAT with a WSM3 first guess a slot keeps the ice and snow of the slot
  set up before it where it is above freezing, and any slot whose file lacks a species that slot's
  (:func:`radar_backgrounds`);
* the retrieved humidity's operator puts kelvin into the Magnus formula's
  Celsius derivative (``da_transform_xtoy_radar.inc``), 4 to 5 times too small
  (:func:`~woof.da.var.obs_wrfda.dlnqs_dt`).

Not ported, refused by name: the reflectivity operators (``use_radar_rf``), the
background-dependent retrieval (``radar_rhv_opt = 2``) and
``cloud_cv_options = 1``.  WRFDA's arithmetic is binary64; the powers are
correctly rounded (:mod:`woof.core.crmath_vec`), so against a glibc build the
words may differ by a libm ulp.

Derived from WRFDA 4.8.1 (``var/da/da_radar``, ``da_obs_io``, ``da_setup_structures``),
public domain; see ``licenses/LICENSE-WRF-public-domain.txt``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from . import innov_wrfda as iw
from .multi_inc import _exact
from .obs_wrfda import (MISSING, MISSING_DATA, MISSING_R, Field, ObsType, WrfdaObs, _date_minutes, _read_record,
                        _togrid, dlnqs_dt, fortran_format_fields)

__all__ = ["RadarOptions", "RadarSite", "RadarReport", "RadarTerm", "read_ob_radar", "write_ob_radar", "radar_obs",
           "radar_obs_fgat", "innovations", "innovations_fgat", "radar_background", "FAILS_ERROR_MAX"]

FAILS_ERROR_MAX = -3
BELOW_MODEL_SURFACE = -6
#: ``qrrc``: no fall speed at or below this rain mixing ratio (g/kg).
QRRC = 0.01
_REPORT = fortran_format_fields("(A12,3X,A19,2X,2(F12.3,2X),F8.1,2X,I6)")
#: Z's coefficients (``Z = c (rho q)**1.75``): rain, wet snow, dry snow, graupel; ``leh2 = 17.5``.
ZRN, ZWS, ZDS, ZGR = 3.63e9, 4.26e11, 9.80e8, 4.33e10
LEH2 = 17.5
#: ``xb%td`` from the relative humidity (``da_trh_to_td``).
L_OVER_RV = 5418.12
RHV = ("rrn", "rsn", "rgr")
#: a level whose retrieval was not needed (WRFDA's -5)
NOT_NEEDED = -5
#: xb's hydrometeors and the first guess's names for them.
_HYDRO = (("qcw", "QCLOUD"), ("qrn", "QRAIN"), ("qci", "QICE"), ("qsn", "QSNOW"), ("qgr", "QGRAUP"))


@dataclass(frozen=True)
class RadarOptions:
    """WRFDA's radar namelist entries (``Registry/registry.var``), its defaults."""

    use_rv: bool = True
    check_max_iv: bool = True
    max_error_rv: float = 5.0
    #: the value that marks an echo-free observation (``radar_non_precip_rf``)
    non_precip_rf: float = -999.99
    #: rain, snow and graupel retrieved from reflectivity (``use_radar_rhv``)
    use_rhv: bool = False
    #: echo-free levels pull a precipitating background towards -15 dBZ (``radar_non_precip_opt = 1``)
    null_echo: bool = False
    #: errors (g/kg) of retrieved rain, snow, graupel (``radar_rhv_err_opt = 2``); None: from the
    #: reflectivity's, clamped to 0.5-1 g/kg (``radar_rhv_err_opt = 1``)
    rhv_errors: tuple | None = None
    #: humidity retrieved from reflectivity (``use_radar_rqv``)
    use_rqv: bool = False
    #: the cloud base's height: "surface" (``cloudbase_calc_opt = 1``) or "level1" (2)
    cloud_base: str = "surface"
    #: the least reflectivity (dBZ) that means cloud (``radar_saturated_rf``)
    saturated_rf: float = 25.0
    #: below ``rqv_thresholds[0]`` dBZ ``rqv_rh[0]`` percent, below ``[1]`` ``rqv_rh[1]``, 100 from there
    #: (``radar_rqv_thresh1/2``, ``radar_rqv_rh1/2``)
    rqv_thresholds: tuple = (40.0, 50.0)
    rqv_rh: tuple = (85.0, 95.0)
    #: the heights (m above sea level) an echo observes humidity in (``radar_rqv_h_lbound/ubound``); None: all
    rqv_heights: tuple | None = None
    #: an echo-free level's humidity, percent over water and over ice (``radar_non_precip_rh_w/i``)
    null_echo_rh: tuple = (95.0, 85.0)

    def __post_init__(self):
        if not (self.use_rv or self.use_rhv or self.use_rqv):
            raise ValueError("radar options with nothing to assimilate (use_rv, use_rhv, use_rqv)")
        if self.cloud_base not in ("surface", "level1"):
            raise ValueError(f"cloud_base {self.cloud_base!r}: 'surface' or 'level1'")
        if not self.rqv_thresholds[0] <= self.rqv_thresholds[1] or min(self.rqv_rh + self.null_echo_rh) <= 0:
            raise ValueError("rqv_thresholds must ascend and the humidities be positive")
        if self.rqv_heights is not None and not (len(self.rqv_heights) == 2
                                                 and 0 <= self.rqv_heights[0] <= self.rqv_heights[1]):
            raise ValueError(f"rqv_heights {self.rqv_heights!r}: two heights, 0 <= lowest <= highest (m)")
        if self.rhv_errors is not None and (len(self.rhv_errors) != 3 or min(self.rhv_errors) <= 0):
            raise ValueError(f"rhv_errors {self.rhv_errors!r}: three positive errors (rain, snow, graupel; g/kg)")
        if not self.use_rhv and self.rhv_errors is not None:
            raise ValueError("rhv_errors belong to the retrieved hydrometeors (use_rhv)")
        if not (self.use_rhv or self.use_rqv) and self.null_echo:
            raise ValueError("null_echo belongs to the retrieved hydrometeors and humidity (use_rhv, use_rqv)")


@dataclass
class RadarReport:
    """One super-observation column: ``height`` (m above sea level), ``rv`` (m/s, positive away from the
    radar) and ``rf`` (dBZ), each ``(value, qc, error)`` arrays over the levels; missing is -888888."""

    date: str
    lat: float
    lon: float
    height: np.ndarray
    rv: np.ndarray
    rv_qc: np.ndarray
    rv_error: np.ndarray
    rf: np.ndarray
    rf_qc: np.ndarray
    rf_error: np.ndarray
    elv: float = 0.0
    platform: str = "FM-128 RADAR"

    @property
    def levels(self) -> int:
        return len(self.height)


@dataclass
class RadarSite:
    """One radar: its name and position (``elv`` the antenna's height, m) and its reports."""

    name: str
    lat: float
    lon: float
    elv: float
    date: str
    reports: list = field(default_factory=list)


# --------------------------------------------------------------------------- the file
def _int(s: str) -> int:
    """An integer field, blank or trimmed off reads 0 (Fortran)."""
    return int(s) if s.strip() else 0


def _num(s: str) -> float:
    s = s.replace(" ", "")
    return float(s.replace("D", "E").replace("d", "E")) if s else 0.0


def _f(x: float, w: int, d: int) -> str:
    s = f"{x:{w}.{d}f}"
    if len(s) > w:
        raise ValueError(f"{x!r} does not fit F{w}.{d}")
    return s


def _i(n: int, w: int) -> str:
    s = f"{int(n):{w}d}"
    if len(s) > w:
        raise ValueError(f"{n!r} does not fit I{w}")
    return s


def read_ob_radar(path) -> list:
    """The radars of an ``ob.radar`` file, values as written (``da_read_obs_radar.inc:63-215``)."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    pos = 0

    def nxt() -> str:
        nonlocal pos
        if pos >= len(lines):
            raise ValueError(f"{path}: ends early")
        pos += 1
        return lines[pos - 1]

    head = nxt()
    try:
        total = int(head[14:17])
    except ValueError:
        raise ValueError(f"{path}: no radar count in columns 15-17 of line 1 ({head!r})") from None
    if total:
        nxt()
    sites = []
    for _ in range(total):
        nxt()
        h = nxt()
        site = RadarSite(name=h[7:19].strip(), lon=_num(h[19:27]), lat=_num(h[29:37]), elv=_num(h[39:47]),
                         date=h[49:68])
        numobs = _int(h[68:74])
        nxt()
        nxt()
        for _ in range(numobs):
            plat, date, lat, lon, elv, nlev = _read_record(nxt(), _REPORT)
            rows = []
            for _ in range(nlev):
                s = nxt()   # (3X, F12.1, 2(F12.3,I4,F12.3,2X))
                rows.append((_num(s[3:15]), _num(s[15:27]), _int(s[27:31]), _num(s[31:43]),
                             _num(s[45:57]), _int(s[57:61]), _num(s[61:73])))
            a = np.array(rows, dtype=np.float64).reshape(-1, 7)
            site.reports.append(RadarReport(
                date=date, lat=lat, lon=lon, elv=elv, platform=plat, height=a[:, 0].copy(),
                rv=a[:, 1].copy(), rv_qc=a[:, 2].astype(np.int64), rv_error=a[:, 3].copy(),
                rf=a[:, 4].copy(), rf_qc=a[:, 5].astype(np.int64), rf_error=a[:, 6].copy()))
        sites.append(site)
    return sites


def write_ob_radar(path, sites: Sequence[RadarSite]) -> Path:
    """Write :func:`read_ob_radar`'s file (WRFDA's ``ob.radar`` layout).  Missing values are -888888."""
    if len(sites) > 999:
        raise ValueError(f"{len(sites)} radars: the file holds 999")
    out = [f"TOTAL NUMBER ={len(sites):3d}", "#-----------------#"]
    for s in sites:
        if len(s.date) != 19:
            raise ValueError(f"date {s.date!r}: expected CCYY-MM-DD_HH:MM:SS")
        most = max((r.levels for r in s.reports), default=0)
        out += ["", f"RADAR  {s.name[:12]:<12}{_f(s.lon, 8, 3)}  {_f(s.lat, 8, 3)}  {_f(s.elv, 8, 1)}  {s.date}"
                    f"{_i(len(s.reports), 6)}{_i(most, 6)}", "#" + "-" * 57 + "#", ""]
        for r in s.reports:
            if len(r.date) != 19:
                raise ValueError(f"date {r.date!r}: expected CCYY-MM-DD_HH:MM:SS")
            out.append(f"{r.platform[:12]:<12}   {r.date}  {_f(r.lat, 12, 3)}  {_f(r.lon, 12, 3)}  "
                       f"{_f(r.elv, 8, 1)}  {_i(r.levels, 6)}")
            for k in range(r.levels):
                out.append(f"   {_f(r.height[k], 12, 1)}"
                           f"{_f(r.rv[k], 12, 3)}{_i(r.rv_qc[k], 4)}{_f(r.rv_error[k], 12, 3)}  "
                           f"{_f(r.rf[k], 12, 3)}{_i(r.rf_qc[k], 4)}{_f(r.rf_error[k], 12, 3)}")
    path = Path(path)
    path.write_text("\n".join(out) + "\n")
    return path


# --------------------------------------------------------------------------- the reader (da_read_obs_radar)
def _field(value, qc, error) -> Field:
    err = np.where((error == 0.0) | (np.abs(error - MISSING_R) < 1.0), 1.0, error)
    return Field(value.copy(), np.where(value == MISSING_R, MISSING_DATA, qc).astype(np.int64), err)


def radar_obs(source, proj, *, time_window_min: str, time_window_max: str, analysis_date: str | None = None,
              ntotal0: int = 0) -> WrfdaObs:
    """``da_read_obs_radar``: the reports inside the window ``[min, max)`` and the domain.

    ``source`` is a path or a list of :class:`RadarSite`; ``proj`` the first
    guess's :class:`~woof.da.var.obs_wrfda.LambertWRFDA`.  Returns a
    :class:`~woof.da.var.obs_wrfda.WrfdaObs` with one type, ``radar``:
    ``rv`` and ``rf`` hold the observed values, ``extra`` each report's
    radar position on the grid (``stn_x``, ``stn_y``) and antenna height
    (``stn_elv``).  ``analysis_date`` is accepted, unused (WRFDA's window
    is the whole assimilation window for every slot's file).
    """
    sites = read_ob_radar(source) if isinstance(source, (str, Path)) else list(source)
    t0, t1 = _date_minutes(time_window_min), _date_minutes(time_window_max)
    ide, jde = proj.ide, proj.jde
    info = {k: [] for k in ("name", "platform", "id", "date", "lat", "lon", "elv", "x", "y", "i", "j", "dx", "dy",
                            "dxm", "dym", "proc_domain", "obs_global_index", "levels")}
    stn = {k: [] for k in ("stn_x", "stn_y", "stn_elv")}
    kept = []
    ntotal = int(ntotal0)
    for s in sites:
        sx, sy = proj.llxy(s.lat, s.lon)
        reps, lats, lons = [], [], []
        for r in s.reports:
            if not t0 <= _date_minutes(r.date) < t1:
                continue
            lon = -180.0 if r.lon == 180.0 else r.lon
            if abs(r.lat) > 89.9999:
                lon = 0.0
            reps.append(r)
            lats.append(r.lat)
            lons.append(lon)
        if not reps:
            continue
        if hasattr(proj, "llxy_array"):
            xs, ys = (a.tolist() for a in proj.llxy_array(lats, lons))
        else:
            xs, ys = zip(*(proj.llxy(a, b) for a, b in zip(lats, lons)))
        for r, lon, x, y in zip(reps, lons, xs, ys):
            i, dx, dxm = _togrid(x, -1, ide + 2)
            j, dy, dym = _togrid(y, -1, jde + 2)
            if int(x) < 1 or int(x) > ide or int(y) < 1 or int(y) > jde:
                continue   # outside_all
            if r.levels < 1 or r.platform[3:6] != "128":
                continue
            ntotal += 1
            if i < 1 or i >= ide or j < 1 or j >= jde:
                continue   # outside
            for k, v in (("name", s.name), ("platform", r.platform), ("id", s.name[:5]), ("date", r.date),
                         ("lat", r.lat), ("lon", lon), ("elv", r.elv), ("x", x), ("y", y), ("i", i), ("j", j),
                         ("dx", dx), ("dy", dy), ("dxm", dxm), ("dym", dym), ("proc_domain", True),
                         ("obs_global_index", ntotal), ("levels", r.levels)):
                info[k].append(v)
            for k, v in (("stn_x", sx), ("stn_y", sy), ("stn_elv", s.elv)):
                stn[k].append(v)
            kept.append(r)
    inf = {}
    for k, v in info.items():
        kind = ("U1" if not v else str) if k in ("name", "platform", "id", "date") else (
            np.int64 if k in ("i", "j", "obs_global_index", "levels") else bool if k == "proc_domain" else np.float64)
        inf[k] = np.asarray(v, dtype=kind)

    def cat(name, dtype=np.float64):
        return np.concatenate([np.asarray(getattr(r, name), dtype=dtype) for r in kept]) if kept \
            else np.zeros(0, dtype=dtype)

    fields = {v: _field(cat(v), cat(v + "_qc", np.int64), cat(v + "_error")) for v in ("rv", "rf")}
    t = ObsType("radar", inf, {"height": cat("height")}, fields,
                {k: np.asarray(v, dtype=np.float64) for k, v in stn.items()})
    return WrfdaObs(types={"radar": t}, ntotal={"radar": ntotal}, analysis_minutes=0.0)


def radar_obs_fgat(sources: Sequence, proj, **window) -> WrfdaObs:
    """``ob01.radar`` .. ``obNN.radar``, one per slot, each filtered by the whole window, joined in slot order."""
    from . import fgat as fm

    if len(sources) < 2:
        raise ValueError("FGAT needs at least two radar files (ob01.radar, ob02.radar, ...)")
    parts, ntotal = [], 0
    for s in sources:
        parts.append(radar_obs(s, proj, ntotal0=ntotal, **window))
        ntotal = parts[-1].ntotal["radar"]
    return fm.concat(parts)


# --------------------------------------------------------------------------- the background
def radar_background(fg, xb: dict) -> dict:
    """``xb`` with the hydrometeors ``da_transfer_wrftoxb`` adds (``qcw qrn qci qsn qgr``, floored at 0).

    Species the first guess lacks are zero, as WRFDA's ``xb`` is; a
    WSM3 first guess (``MP_PHYSICS = 3``) holds ice and snow in its cloud
    and rain at and below 273.15 K.
    """
    f = fg.fields
    out = dict(xb)
    shape = np.shape(xb["t"])
    for key, name in _HYDRO:
        out[key] = np.maximum(np.asarray(f[name], dtype=np.float64), 0.0) if name in f else np.zeros(shape)
    out.update({k: np.asarray(f[n], dtype=np.float64) for k, n in (("t2", "T2"), ("q2", "Q2")) if n in f})
    if int(fg.attrs.get("MP_PHYSICS", 0)) == 3:
        cold = np.asarray(xb["t"]) <= 273.15
        for ice, water in (("qci", "qcw"), ("qsn", "qrn")):
            out[ice] = np.where(cold, out[water], out[ice])
            out[water] = np.where(cold, 0.0, out[water])
    return out


def radar_backgrounds(fgs, xbs, first, xb0) -> list:
    """:func:`radar_background` for each FGAT slot (``fgs``, their ``xbs``).

    WRFDA sets up the analysis-time first guess (``first``, ``xb0``), then the
    slots from the last to the first in one ``xb``.  For a WSM3 file it never
    resets ice and snow where a slot is above freezing, so a slot keeps what
    the one before it had there: exact mode does the same, by default each
    slot has its own.  Nor does it reset a species a slot's file lacks (a
    ``wrfinput`` as the first slot has no ice, snow or graupel): exact mode
    keeps the later slot's and takes the scheme from ``first`` (WRFDA reads
    the namelist's); by default the species is zero there and each file
    names its own scheme.
    """
    if _exact():
        names, fgs = [n for _, n in _HYDRO], [copy.copy(f) for f in fgs]
        held = {n: first.fields[n] for n in names if n in first.fields}
        for f in reversed(fgs):
            held.update({n: f.fields[n] for n in names if n in f.fields})
            f.fields = {**f.fields, **held}
            f.attrs = {**f.attrs, "MP_PHYSICS": first.attrs.get("MP_PHYSICS", 0)}
    out = [radar_background(f, x) for f, x in zip(fgs, xbs)]
    if _exact():
        last = radar_background(first, xb0)
        for f, b in zip(reversed(fgs), reversed(out)):
            if int(f.attrs.get("MP_PHYSICS", 0)) == 3:
                warm = np.asarray(b["t"]) > 273.15
                for k, name in (("qci", "QICE"), ("qsn", "QSNOW")):
                    if name not in f.fields:
                        b[k] = np.where(warm, last[k], b[k])
            last = b
    return out


# --------------------------------------------------------------------------- innovations
def _levels(height: np.ndarray, rep: np.ndarray, vh: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """``da_to_zk`` of every height in its report's column ``vh[rep]`` (:func:`innov_wrfda.to_zk`'s words)."""
    zk = np.full(height.size, MISSING_R)
    nz = vh.shape[1]
    for a in range(0, height.size, chunk):
        h = height[a:a + chunk, None]
        v = vh[rep[a:a + chunk]]
        hit = (h >= v[:, :-1]) & (h <= v[:, 1:])
        ok = hit.any(axis=1) & ~((h[:, 0] < v[:, 0]) | (h[:, 0] > v[:, nz - 1]))
        k = np.argmax(hit, axis=1)
        n = np.flatnonzero(ok)
        lo, hi = v[n, k[n]], v[n, k[n] + 1]
        zk[a + n] = (k[n] + 1).astype(np.float64) + (lo - h[n, 0]) / (lo - hi)
    return zk


def _pow(x, y: float) -> np.ndarray:
    from woof.core import crmath_vec as cv

    x = np.asarray(x, dtype=np.float64)
    return cv.pow_(x, y) if x.size else x.copy()


def _wh(w) -> np.ndarray:
    return 0.5 * (w[..., :-1] + w[..., 1:])


def _beam(t: ObsType, ds: float):
    """``xr``, ``yr``, ``zr`` and ``r`` of every level."""
    rep = np.repeat(np.arange(t.nlocal), t.info["levels"])
    x = (ds * (t.info["x"] - t.extra["stn_x"]))[rep]
    y = (ds * (t.info["y"] - t.extra["stn_y"]))[rep]
    z = t.coords["height"] - t.extra["stn_elv"][rep]
    return rep, x, y, z, np.sqrt(x * x + y * y + z * z)


def background_dbz(qrn, qsn, qgr, tc, rho) -> np.ndarray:
    """``da_radar_rf`` in dBZ: the reflectivity of rain, snow and graupel (snow wet from 0 degrees C up)."""
    zr, zg = (c * (rho * np.maximum(0.0, q)) ** 1.75 for c, q in ((ZRN, qrn), (ZGR, qgr)))
    zs = np.where(tc < 0.0, ZDS, ZWS) * (rho * np.maximum(0.0, qsn)) ** 1.75
    return 10.0 * np.log10(np.maximum(zr + zs + zg, 1.0e-20))


def retrieve(dbz, tc, rho, *, exact: bool | None = None):
    """Rain, snow and graupel (kg/kg) from reflectivity, ``radar_rhv_opt = 1``; ``None`` species are NaN.

    ``dbz`` over 65 counts as 65.  Above 5 degrees C all of ``Z`` is rain, below
    -5 none; in between rain's part is ``(tc + 5) / 10``.  The rest is shared
    by snow (wet from 0 degrees C up) and graupel in proportion to their
    coefficients.
    """
    exact = _exact() if exact is None else exact
    z = 10.0 ** (np.minimum(dbz, 65.0) * 0.1)
    rain = np.where(tc >= 5.0, 1.0, np.where(tc >= -5.0, (tc + 5.0) / 10.0, 0.0))
    wet = tc >= 0.0
    cs = np.where(wet, ZWS, ZDS)
    snow, graupel = (np.where(tc >= -5.0, 1.0 - rain, 1.0) * c / (cs + ZGR) for c in (cs, ZGR))

    def q(part, c):
        with np.errstate(divide="ignore"):
            return np.where(part > 0.0, np.exp(np.log(part * z / c) / 1.75) / rho, np.nan)

    qs = q(snow, cs)
    if exact:   # da_get_innov_vector_radar.inc: "model_tc > 0" takes wet snow, whose part exists from 0 up
        qs = np.where((tc == 0.0) & (snow > 0.0), 0.0, qs)
    return q(rain, ZRN), qs, q(graupel, ZGR)


def _echoes(t: ObsType, o: RadarOptions, ob_rf, inside, tc, rho, model):
    """Where reflectivity is usable, where it says echo-free, and the background's dBZ; ``rf`` gets its O-B."""
    good = inside & (np.abs(ob_rf - MISSING_R) > 1.0) & (t.fields["rf"].qc >= 0)
    bg = background_dbz(*model, tc, rho)
    t.extra["bg_rf"] = np.where(good, bg, MISSING_R)
    t.fields["rf"].inv[good] = ob_rf[good] - bg[good]
    return good, good & (np.abs(ob_rf - o.non_precip_rf) < 0.1), bg


def cloud_base(xb: dict, geo, t: ObsType, option: str) -> np.ndarray:
    """The cloud base above which echoes observe humidity, m above sea level, per report (``cloudbase_calc_opt``)."""
    exact = _exact()
    if not t.nlocal:
        return np.zeros(0)
    if option == "surface":
        if "t2" not in xb or "q2" not in xb or np.any(np.asarray(xb["q2"]) <= 0.0):
            raise ValueError("the cloud base from the surface needs T2 and a positive Q2 in the first guess "
                             "(or cloud_base='level1')")
        h, p, tt, q = (_surface(xb[k], geo, exact) for k in ("terr", "psfc", "t2", "q2"))
        td = 1.0 / (1.0 / 273.15 - 461.51 / 2.501e6 * np.log(q * p / 0.622 / 611.2))
        return np.minimum(3000.0, np.maximum(h + 500.0, h + 125.0 * (tt - td)))
    tk = np.asarray(xb["t"][..., 0], dtype=np.float64)
    rh = np.clip(100.0 * np.asarray(xb["q"][..., 0]) / np.asarray(xb["qs"][..., 0]), 10.0, 105.0)
    zlcl = 125.0 * (tk - np.minimum(tk, 1.0 / (1.0 / tk - np.log(rh / 100.0) / L_OVER_RV)))
    return np.maximum(_surface(zlcl, geo, exact), zlcl.mean()) + t.extra["stn_elv"]


def _humidity(t: ObsType, o: RadarOptions, ob_rf, inside, tc, rho, model, qv, qs, base) -> None:
    """The ``use_radar_rqv`` part of ``da_get_innov_vector_radar`` (``qv``, ``qs`` at the levels, ``base`` per report)."""
    good, null, bg = _echoes(t, o, ob_rf, inside, tc, rho, model)
    z = np.asarray(t.coords["height"], dtype=np.float64)
    lcl = np.repeat(base, t.info["levels"])
    f = Field(np.zeros(z.size), np.full(z.size, MISSING_DATA, dtype=np.int64),
              np.where(inside, np.maximum(0.0005, 0.1 * qs), MISSING_R))
    f.qc[good] = NOT_NEEDED
    if o.use_rhv and o.null_echo:   # WRFDA leaves the level before its humidity where the background is dry too
        f.qc[null & (bg <= -15.0)] = MISSING_DATA
    dry = null & (bg >= 20.0) & (z > lcl) if o.null_echo else np.zeros_like(null)
    tk = np.where(inside, tc, 0.0) + 273.15   # nothing is interpolated outside the column
    ice = qs * np.exp((2.837e6 - 2.501e6) / 461.5 * (1.0 / 273.15 - 1.0 / tk))
    part = np.clip((tc + 5.0) / 10.0, 0.0, 1.0)
    want = part * 0.01 * o.null_echo_rh[0] * qs + (1.0 - part) * 0.01 * o.null_echo_rh[1] * ice
    f.inv[dry] = np.minimum(0.0, want[dry] - qv[dry])
    f.error[dry] = np.maximum(0.0005, 0.10 * qs[dry])
    wet = good & ~null & (ob_rf >= o.saturated_rf) & (z >= lcl)
    if o.rqv_heights is not None:
        wet &= (z >= o.rqv_heights[0]) & (z <= o.rqv_heights[1])
    rh = np.where(ob_rf < o.rqv_thresholds[0], o.rqv_rh[0], np.where(ob_rf < o.rqv_thresholds[1], o.rqv_rh[1], 100.0))
    want = np.where(rh == 100.0, qs, 0.01 * rh * qs)
    f.inv[wet] = np.maximum(0.0, want[wet] - qv[wet])
    f.error[wet] = np.maximum(0.001, 0.20 * want[wet])
    f.qc[dry | wet] = 0
    t.extra["ob_null"] = null.astype(np.float64)
    t.fields["rqv"] = f


def _retrieved(t: ObsType, o: RadarOptions, ob_rf, inside, tc, rho, model) -> None:
    """The ``use_radar_rhv`` part of ``da_get_innov_vector_radar`` (first outer loop)."""
    f = t.fields["rf"]
    exact = _exact()
    good, null, bg = _echoes(t, o, ob_rf, inside, tc, rho, model)
    dbz = ob_rf.copy()
    if o.null_echo:
        dry = null & (bg <= -15.0)
        dbz[null] = -15.0
    else:
        dry = np.zeros_like(null) if exact else null
    use = good & ~dry
    got = retrieve(dbz[use], tc[use], rho[use], exact=exact)
    if dry.any():
        f.qc[dry] = NOT_NEEDED
    for n, v in enumerate(RHV):
        g = Field(np.full(ob_rf.size, MISSING_R), np.full(ob_rf.size, MISSING_DATA, dtype=np.int64),
                  np.full(ob_rf.size, MISSING_R))
        g.qc[dry] = NOT_NEEDED
        q, rows = got[n], np.flatnonzero(use)
        have = ~np.isnan(q)
        if o.rhv_errors is None:
            e = f.error[use] * np.where(have, q, MISSING_R) * np.log(10.0) / LEH2
            g.error[use] = np.minimum(0.001, np.maximum(0.0005, e))
        else:
            g.error[use] = o.rhv_errors[n] * 0.001
        g.qc[rows[have]] = 0
        g.inv[rows[have]] = q[have] - model[n][rows[have]]
        t.fields[v] = g


def _surface(f, geo, exact: bool) -> np.ndarray:
    """A 2-D field at the reports: bilinear, or with WRFDA's exchanged corner weights."""
    if not geo.nrep:
        return np.zeros(0)
    f = np.asarray(f, dtype=np.float64)
    if not exact:
        return iw.interp_lin_2d(f, geo)
    i, j, dx, dy, dxm, dym = geo.h
    return dxm * (dym * f[i, j] + dy * f[i + 1, j]) + dx * (dym * f[i, j + 1] + dy * f[i + 1, j + 1])


def innovations(obs: WrfdaObs, xb: dict, *, options: RadarOptions | None = None) -> WrfdaObs:
    """``da_get_innov_vector_radar`` (first outer loop) and ``da_check_max_iv_radar``.

    ``obs`` is :func:`radar_obs`'s output, ``xb`` the slot's background
    (:func:`radar_background`).  Returns a copy whose ``rv`` holds
    ``(O-B, qc, error)``, with the background at the observations
    (``model_*``), the level positions and ``height_qc`` in ``extra``.
    """
    o = options or RadarOptions()
    iv = copy.deepcopy(obs)
    t = iv.types["radar"]
    ob = {v: t.fields[v].inv.copy() for v in ("rv", "rf")}
    for v in ("rv", "rf"):   # da_fill_obs_structures_radar: a value flagged missing is not copied
        ob[v][~(t.fields[v].qc - MISSING_DATA > 1)] = 0.0
        t.fields[v].inv[:] = 0.0
    nz = np.shape(xb["t"])[2]
    rep, x, y, z, r = _beam(t, float(xb["ds"]))
    n = rep.size
    if n:
        vh = iw._hcol(np.asarray(xb["h"], dtype=np.float64), *iw._w(t.info))
        zk = _levels(t.coords["height"], rep, vh)
    else:
        zk = np.zeros(0)
    t.extra["zk"] = zk
    t.extra["height_qc"] = np.where(zk < 1.0, BELOW_MODEL_SURFACE, MISSING).astype(np.int64)
    geo = iw.Geometry.of(t, nz)
    t.extra["geometry"] = geo

    def at(name):
        return iw.interp_lin_3d(np.asarray(xb[name], dtype=np.float64), geo)

    p, rho, qrn = at("p"), at("rho"), at("qrn")
    ps = _surface(xb["psac"], geo, _exact()) + float(xb["ptop"])
    t.extra.update(model_p=p, model_rho=rho, model_qrn=qrn, model_ps=ps)
    inside = t.extra["height_qc"] != BELOW_MODEL_SURFACE
    f = t.fields["rv"]
    if o.use_rv:
        f.qc[inside & (np.abs(ob["rv"] - o.non_precip_rf) < 0.1)] = MISSING_DATA
        use = np.flatnonzero(inside & (f.qc >= 0) & (np.abs(ob["rv"] - MISSING_R) > 1.0))
        vt = np.zeros(use.size)
        qg = qrn[use] * 1000.0
        wet = np.flatnonzero(qg > QRRC)
        m = use[wet]
        vt[wet] = 5.4 * _pow(ps[rep[m]] / p[m], 0.4) * _pow(qg[wet], 0.125) * _pow(rho[m], 0.125)
        w = iw.interp_lin_3d(_wh(np.asarray(xb["w"], dtype=np.float64)), geo)
        rv = at("u")[use] * x[use] + at("v")[use] * y[use] + (w[use] - vt) * z[use]
        f.inv[use] = ob["rv"][use] - rv / r[use]
        if o.check_max_iv:
            iw._max_error_qc(f, f.qc > FAILS_ERROR_MAX, o.max_error_rv)
    else:
        f.qc[f.qc >= 0] = NOT_NEEDED
    if o.use_rhv or o.use_rqv:
        args = (t, o, ob["rf"], inside, at("t") - 273.15, rho, (qrn, at("qsn"), at("qgr")))
        if o.use_rqv:
            _humidity(*args, at("q"), at("qs"), cloud_base(xb, geo, t, o.cloud_base))
        if o.use_rhv:
            _retrieved(*args)
    return iv


def innovations_fgat(obs: WrfdaObs, xbs: Sequence[dict], **kw) -> WrfdaObs:
    """Each slot's reports against its own background, joined in slot order (``plocal`` kept)."""
    from . import fgat as fm

    nt = len(obs.plocal["radar"]) - 1
    if len(xbs) != nt:
        raise ValueError(f"{nt} radar slots but {len(xbs)} first guesses")
    out = fm.concat([innovations(fm.slot(obs, n), xbs[n], **kw) for n in range(nt)], kte=np.shape(xbs[0]["t"])[2])
    out.ntotal = dict(obs.ntotal)
    return out


# --------------------------------------------------------------------------- H' and H'^T
_QOF = {"rrn": "qrn", "rsn": "qsn", "rgr": "qgr"}


class RadarTerm:
    """``da_transform_xtoy_radar`` and its adjoint as a :class:`~woof.da.var.cost.ObsTerm`.

    ``iv`` is :func:`innovations`' output (each report's ``H'`` is about its
    own slot's background), ``xb`` gives the grid.  ``y`` is ``rv`` over every
    report's levels, then the retrieved ``rrn``, ``rsn``, ``rgr`` and ``rqv``
    when ``iv`` has them; ``mask`` is ``qc >= 0`` in the model column; :meth:`jo_split` is
    ``da_jo_and_grady_radar``'s sum.  ``x`` may carry ``qrn`` (hydrometeor
    control variables) and ``w`` ``(nx, ny, nz+1)`` (4D-Var); without them
    those increments are zero.  :meth:`ad` returns ``qrn`` when ``with_hydro``
    (with ``qsn`` and ``qgr`` when they are observed) and ``w`` when ``with_w``.
    """

    kind = "radar"

    def __init__(self, iv: WrfdaObs, xb: dict, *, with_hydro: bool = False, with_w: bool = False):
        from .obsop_wrfda import _Interp

        t = iv.types["radar"]
        self.t = t
        self.with_hydro, self.with_w = bool(with_hydro), bool(with_w)
        self.shape = tuple(int(n) for n in np.shape(xb["t"]))
        self.fields = ("rv",) + tuple(v for v in RHV + ("rqv",) if v in t.fields)
        if set(RHV) & set(self.fields) and not self.with_hydro:
            raise ValueError("retrieved hydrometeors need hydrometeor control variables (cloud_cv_options 2 or 3)")
        self.m = len(t.fields["rv"])
        # one slot of FGAT's (fgat.slot) comes without the geometry
        self.interp = _Interp(t.extra.get("geometry") or iw.Geometry.of(t, self.shape[2]), self.shape[2])
        rep, self.x, self.y, self.z, self.r = _beam(t, float(xb["ds"]))
        self.d = np.concatenate([t.fields[v].inv for v in self.fields]).astype(np.float64)
        self.err = np.concatenate([t.fields[v].error for v in self.fields]).astype(np.float64)
        inside = t.extra["height_qc"] != BELOW_MODEL_SURFACE
        self.use = {v: inside & (t.fields[v].qc >= 0) for v in self.fields}
        self.mask = np.concatenate([self.use[v] for v in self.fields])
        # vt' = c1 qrn' c2 (qrn' in g/kg)
        qg = t.extra["model_qrn"] * 1000.0
        self.c1, self.c2 = np.zeros(self.m), np.zeros(self.m)
        n = np.flatnonzero(self.use["rv"] & (qg > QRRC))
        alpha = _pow(t.extra["model_ps"][rep[n]] / t.extra["model_p"][n], 0.4)
        self.c1[n] = 0.675 * alpha * _pow(qg[n], -0.875)
        self.c2[n] = _pow(t.extra["model_rho"][n], 0.125)
        self.wet = np.zeros(self.m, dtype=bool)
        self.wet[n] = True
        self.gkg_adj = 0.001 if _exact() else 1000.0   # g/kg per kg/kg, transposed (WRFDA's is the inverse)
        if "rqv" in self.fields:   # d(rqv)/dT, at the analysis-time background in FGAT too, as WRFDA
            at = self.interp.tl3
            self.cq = dlnqs_dt(at(np.asarray(xb["t"], dtype=np.float64))) * at(np.asarray(xb["q"], dtype=np.float64))
        rows = np.flatnonzero(np.repeat(np.asarray(t.info["proc_domain"], dtype=bool), t.info["levels"]))
        self._groups = [("radar", [(v, k * self.m + rows) for k, v in enumerate(self.fields)])] if t.nlocal else []

    @property
    def size(self) -> int:
        return self.d.size

    def jo_split(self):
        return self._groups

    def tl(self, x: dict):
        def at(a):
            return self.interp.tl3(np.asarray(_host(a), dtype=np.float64))

        w = at(_wh(np.asarray(_host(x["w"]), dtype=np.float64))) if "w" in x else np.zeros(self.m)
        vt = np.zeros(self.m)
        if "qrn" in x:
            vt = self.c1 * (at(x["qrn"]) * 1000.0) * self.c2
        ok = self.use["rv"]
        y = np.zeros(self.size)
        rv = at(x["u"]) * self.x + at(x["v"]) * self.y + (w - vt) * self.z
        y[:self.m][ok] = rv[ok] / self.r[ok]
        for k, v in enumerate(self.fields[1:], start=1):
            if v == "rqv":
                y[k * self.m:(k + 1) * self.m] = np.where(self.use[v], at(x["q"]) + self.cq * at(x["t"]), 0.0)
            elif _QOF[v] in x:
                y[k * self.m:(k + 1) * self.m] = np.where(self.use[v], at(x[_QOF[v]]), 0.0)
        return y

    def ad(self, y) -> dict:
        y = np.asarray(_host(y), dtype=np.float64)
        ok = self.use["rv"]
        rv = np.zeros(self.m)
        rv[ok] = y[:self.m][ok] / self.r[ok]
        nx, ny, nz = self.shape
        g = {k: np.zeros(self.shape) for k in ("u", "v", "t", "q", "p", "rho")}
        g["psfc"] = np.zeros((nx, ny))
        if self.with_w:
            wh = np.zeros(self.shape)
            self.interp.ad3(wh, rv * self.z)
            gw = np.zeros((nx, ny, nz + 1))
            gw[..., :-1] = 0.5 * wh
            gw[..., 1:] = gw[..., 1:] + 0.5 * wh
            g["w"] = gw
        if self.with_hydro:
            q = {"qrn": np.zeros(self.m)}
            for k, v in enumerate(self.fields[1:], start=1):
                if v == "rqv":
                    continue
                q[_QOF[v]] = np.where(self.use[v], y[k * self.m:(k + 1) * self.m], 0.0)
            vt = -rv * self.z
            q["qrn"] = np.where(self.wet, q["qrn"] + vt * self.c1 * self.c2 * self.gkg_adj, q["qrn"])
            for name, a in q.items():
                g[name] = np.zeros(self.shape)
                self.interp.ad3(g[name], a)
        if "rqv" in self.fields:
            k = self.fields.index("rqv")
            r = np.where(self.use["rqv"], y[k * self.m:(k + 1) * self.m], 0.0)
            self.interp.ad3(g["q"], r)
            self.interp.ad3(g["t"], self.cq * r)
        self.interp.ad3(g["v"], rv * self.y)
        self.interp.ad3(g["u"], rv * self.x)
        return g


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)
