"""WRFDA's lightning data assimilation (``use_lightningobs``) as a variational observation type (EXPERIMENTAL).

A port of WRFDA 4.8.1's ``var/da/da_lightning`` (identical to 4.7.1's) and its reader
``var/da/da_obs_io/da_read_obs_lightning.inc`` / ``da_scan_obs_lightning.inc``.  The method is Chen, Sun,
Qie et al.'s (the code's authors): a flash rate at a point becomes three pseudo-observation profiles on the
model levels,

* vertical velocity ``w(k) = wmax * coff(k)``, ``wmax`` 5, 8, 12 or 15 m/s by flash-rate bin
  (``min_flashrate`` + 0-10, 10-20, 20-30, above 30), error ``max(1, 0.2 |w|)``;
* divergence ``div(k) = -wmax (coff(k) - coff(k-1)) / (height(k) - height(k-1))``, error
  ``max(1e-4, 0.2 |div|)``;
* water vapour ``qv(k) = 0.01 (2 rh_indicator + lightning_min_rh) qs_b(k)`` between the lifting condensation
  level and 15 km, for a flash rate of at least 10, error ``max(0.001, 0.2 qv)``,

where ``height(k)`` and ``coff(k)`` (the normalised ``w`` profile) are in the observation file, one row per
model level.  ``w`` and ``div`` exist from level 2 up; ``Jo`` and its gradient sum levels 2 and up only
(``da_jo_and_grady_lightning.inc:25``, ``da_calculate_grady_lightning.inc:20``).

The operators, word for word (binary64, WRFDA's statement order; WRFDA's file:line in brackets):

* innovation (``da_get_innov_vector_lightning.inc``): ``w`` bilinear in ``xb%w`` on full level ``k``
  [57-60]; ``div`` from ``da_div_profile`` on ``xb%u``, ``xb%v`` (mass points) [66-67]; ``qv`` against
  ``xb%q(i,j,k)`` at the report's south-west mass point, floored at zero [72-73]; then the max-innovation
  check with ``max_error_lda_w``, ``_div``, ``_qv`` (``da_check_max_iv_lightning.inc``).
* ``H'`` (``da_transform_xtoy_lightning.inc``): ``w`` is ``xa%w(i,j,k)`` at the south-west point, without
  the innovation's interpolation [44-48]; ``div`` the same stencil on ``xa%u``, ``xa%v`` [50-58]; ``qv`` is
  ``xa%q(i,j,k) + 17.67 * 243.5 / (xb%t + 243.5)**2 * xb%q * xa%t`` [61-67], a Magnus derivative written
  for degrees Celsius and evaluated with ``xb%t`` in kelvin.  woof converts ``xb%t`` to Celsius
  (:func:`~woof.da.var.obs_wrfda.dlnqs_dt`: WRFDA's factor is 4 to 5 times too small) and keeps WRFDA's
  words in exact mode (``GPUWM_WRF_EXACT=1``).
* ``H'^T`` (``da_transform_xtoy_lightning_adj.inc``, ``da_div_profile_adj.inc``): the scatters, report by
  report.

In 3D-Var and FGAT WRFDA's ``xa%w`` is zero unless ``cloud_cv_options`` or radar make it (not ported), so
the ``w`` pseudo-observations add a constant to ``Jo``.  In 4D-Var each slot's ``xa%w`` is the TL model's
``g_w_2`` (``da_transfer_wrftltoxa.inc:166``), so ``w`` is active there.

Where woof differs from WRFDA (docs/var.md, "Lightning"):

* FGAT/4D-Var: WRFDA's lightning reader restarts ``nlocal`` at zero for every ``obNN.lightning``
  (``da_read_obs_lightning.inc:36``) and its scan stores each file's own count as ``plocal(n)``
  (``da_setup_obs_structures_lightning.inc:31-33``), so a later slot's reports overwrite an earlier one's and
  the slot boundaries are wrong unless only the last slot has reports.  woof keeps every slot's reports
  (``plocal`` cumulative, as WRFDA's other types).  With reports in the last slot only, both agree.
* ``proc_domain``: WRFDA copies ``platform%loc%proc_domain``, which ``da_llxy`` never sets
  (``da_read_obs_lightning.inc:194``); in the 4.8.1 oracle build it is true for every report read (``Jo``
  counts them all; ``gts_omb_oma_01`` lists them all), which is the one-tile test woof applies.
* A variable WRFDA does not use (``use_lightning_w`` etc. false) keeps ``qc = 0`` and ``inv = 0`` in WRFDA;
  woof marks it ``missing_data``.  ``Jo``, the gradient and the analysis are the same.
* A report whose divergence stencil reaches beyond the domain (``i`` or ``j`` within two points of the
  east or north edge) reads WRFDA's halo; woof refuses it by name.

The observation file (``ob.lightning``; ``obNN.lightning`` per FGAT slot) is WRFDA's own fixed format:
:func:`write_ob_lightning` writes it, :func:`read_ob_lightning` reads it, and :func:`flashes_to_reports`
makes reports from a flash list (:mod:`woof.obs.lightning`).

Derived from WRFDA 4.8.1 (``var/da/da_lightning``, ``var/da/da_obs_io/da_read_obs_lightning.inc``,
``da_scan_obs_lightning.inc``, ``var/da/da_setup_structures/da_setup_obs_structures_lightning.inc``,
``var/da/da_physics/da_trh_to_td.inc``, ``var/da/da_tools/da_max_error_qc.inc``), public domain; see
``licenses/LICENSE-WRF-public-domain.txt``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .obs_wrfda import (MISSING_DATA, MISSING_R, Field, ObsType, WrfdaObs, _libm, _read_record,
                        dlnqs_dt, fortran_format_fields)

__all__ = ["LightningOptions", "LightningReport", "LightningFile", "LightningTerm", "read_ob_lightning",
           "write_ob_lightning", "lightning_obs", "lightning_obs_fgat", "innovations", "innovations_fgat",
           "flashes_to_reports", "default_w_profile", "level_table", "lightning_slots", "FIELDS"]

FIELDS = ("w", "div", "qv")
FAILS_ERROR_MAX = -3
#: ``da_control.f90``: ``L_over_Rv``.
L_OVER_RV = 5418.12
_HEAD = fortran_format_fields("(A12,1X,A19,1X,I6,2(F12.3,2X),F8.1,1X,A5)")
_RATE = fortran_format_fields("(F12.3,I4,F12.3,I4)")
_LEVEL = fortran_format_fields("(2F12.3)")


@dataclass(frozen=True)
class LightningOptions:
    """WRFDA's lightning namelist entries (``Registry/registry.var:180-185, 240-242``).

    WRFDA's registry defaults ``use_lightning_w``, ``_div`` and ``_qv`` to false (nothing is assimilated);
    woof's defaults use all three.
    """

    use_w: bool = True
    use_div: bool = True
    use_qv: bool = True
    min_flashrate: float = 2.0
    lightning_min_rh: float = 85.0
    check_max_iv: bool = True
    max_error_lda_w: float = 5.0
    max_error_lda_div: float = 5.0
    max_error_lda_qv: float = 5.0


@dataclass
class LightningReport:
    """One report of the observation file: a flash rate at a point."""

    date: str
    lat: float
    lon: float
    flashrate: float
    qc: int = 0
    error: float = 0.0
    rh_indicator: int = 0
    elv: float = 0.0
    id: str = "LIGHT"
    platform: str = "FM-LIGHTNING"
    levels: int = 0


@dataclass
class LightningFile:
    """An ``ob.lightning``: the level table and the reports."""

    height: np.ndarray
    coff: np.ndarray
    reports: list = field(default_factory=list)
    info: list = field(default_factory=list)

    @property
    def nlevels(self) -> int:
        return int(len(self.height))


# --------------------------------------------------------------------------- the file
def _f(x: float, w: int, d: int) -> str:
    s = f"{x:{w}.{d}f}"
    if len(s) > w:
        raise ValueError(f"{x!r} does not fit F{w}.{d}")
    return s


def write_ob_lightning(path, height: Sequence[float], coff: Sequence[float], reports: Sequence[LightningReport],
                       *, info: Sequence[str] = ()) -> Path:
    """Write WRFDA's lightning observation file (what ``da_scan_obs_lightning``/``da_read_obs_lightning`` read).

    Layout: ``TOTAL =`` with the report count in columns 8-14 (I7); ``LEVELS =`` with the level count in
    columns 9-15; one free line; ``(2F12.3)`` ``height, coff`` per level (level 1 is the model's lowest);
    free header lines (``info``) up to a line starting ``data  ``; one free line; then per report
    ``(A12,1X,A19,1X,I6,2(F12.3,2X),F8.1,1X,A5)`` platform, date, levels, lat, lon, elevation, id and
    ``(F12.3,I4,F12.3,I4)`` flash rate, qc, error, rh_indicator.  WRFDA reads qc and error but does not use
    them.
    """
    height = np.asarray(height, dtype=np.float64)
    coff = np.asarray(coff, dtype=np.float64)
    if height.shape != coff.shape or height.ndim != 1 or not height.size:
        raise ValueError("height and coff must be one non-empty profile each, of equal length")
    lines = [f"TOTAL ={len(reports):7d}", f"LEVELS ={height.size:7d}", "#  height (m)   w coefficient"]
    lines += [_f(h, 12, 3) + _f(c, 12, 3) for h, c in zip(height, coff)]
    for s in info:
        if s.startswith("data  "):
            raise ValueError("an info line must not start with 'data  '")
        lines.append(s)
    lines += ["data  ", "#platform    date                levels         lat           lon      elv   id"]
    for r in reports:
        if len(r.date) != 19:
            raise ValueError(f"date {r.date!r}: expected CCYY-MM-DD_HH:MM:SS")
        lines.append(f"{r.platform[:12]:<12} {r.date} {int(r.levels or height.size):6d}{_f(r.lat, 12, 3)}  "
                     f"{_f(r.lon, 12, 3)}  {_f(r.elv, 8, 1)} {r.id[:5]:<5}")
        lines.append(f"{_f(r.flashrate, 12, 3)}{int(r.qc):4d}{_f(r.error, 12, 3)}{int(r.rh_indicator):4d}")
    path = Path(path)
    path.write_text("\n".join(lines) + "\n")
    return path


def read_ob_lightning(path) -> LightningFile:
    """Read a lightning observation file as WRFDA does (``da_read_obs_lightning.inc:53-115``)."""
    lines = Path(path).read_text().splitlines()
    it = iter(lines)

    def nxt():
        try:
            return next(it)
        except StopIteration:
            raise ValueError(f"{path}: ends early") from None

    total_line, levels_line = nxt(), nxt()
    total = _read_record(total_line[7:14], [("I", 7, 0)])[0]
    nlevels = _read_record(levels_line[8:15], [("I", 7, 0)])[0]
    if nlevels < 1:
        raise ValueError(f"{path}: {nlevels} levels")
    nxt()
    hc = np.array([_read_record(nxt(), _LEVEL) for _ in range(nlevels)], dtype=np.float64)
    info = []
    while True:
        s = nxt()
        if s[:6] == "data  ":
            break
        info.append(s)
    nxt()
    reports = []
    for _ in range(total):
        plat, date, levels, lat, lon, elv, sid = _read_record(nxt(), _HEAD)
        rate, qc, err, rh = _read_record(nxt(), _RATE)
        reports.append(LightningReport(date=date, lat=lat, lon=lon, flashrate=rate, qc=qc, error=err,
                                       rh_indicator=rh, elv=elv, id=sid, platform=plat.rstrip(), levels=levels))
    return LightningFile(hc[:, 0].copy(), hc[:, 1].copy(), reports, info)


# --------------------------------------------------------------------------- the reader (da_read_obs_lightning)
def _td1(xb: dict, i: int, j: int, lm) -> float:
    """``xb%td(i,j,1)``: ``da_tpq_to_rh`` then ``da_trh_to_td`` (1-based ``i``, ``j``)."""
    t = float(xb["t"][i - 1, j - 1, 0])
    rh = 100.0 * float(xb["q"][i - 1, j - 1, 0]) / float(xb["qs"][i - 1, j - 1, 0])
    if rh < 10.0:
        rh = 10.0
    elif rh > 105.0:
        rh = 105.0
    invdifftd = lm.log(rh / 100.0) / L_OVER_RV
    invtd = 1 / t - invdifftd
    td = 1.0 / invtd
    return t if td > t else td


def _wmax(rate: float, mn: float) -> float | None:
    if mn <= rate <= mn + 10.0:
        return 5.0
    if mn + 10.0 < rate <= mn + 20.0:
        return 8.0
    if mn + 20.0 < rate <= mn + 30.0:
        return 12.0
    if rate > mn + 30.0:
        return 15.0
    return None


def _togrid(x: float, ib: int, ie: int):
    i = int(x)
    if i < ib:
        i = ib
    elif i >= ie:
        i = ie - 1
    dx = x - float(i)
    return i, dx, 1.0 - dx


def lightning_obs(source, proj, xb: dict, *, options: LightningOptions | None = None,
                  libm: str = "correctly-rounded", edge: str = "refuse") -> WrfdaObs:
    """``da_read_obs_lightning``: the reports inside the domain with their pseudo-observations.

    ``source`` is a path or a :class:`LightningFile`; ``proj`` the first guess's
    :class:`~woof.da.var.obs_wrfda.LambertWRFDA`; ``xb`` the background WRFDA holds when it reads the file
    (the analysis-time first guess, also in FGAT and 4D-Var): ``t``, ``q``, ``qs`` and ``terr``.  Returns a
    :class:`~woof.da.var.obs_wrfda.WrfdaObs` with one type, ``lightning`` (fields ``w``, ``div``, ``qv``
    holding the observed values; coordinate ``height``, the file's).  No time window applies (WRFDA reads
    every report).  A report whose divergence stencil leaves the domain is refused; ``edge="missing"`` reads
    it without its divergence (``multi_inc = 2``, which then calls :func:`check_edges`).
    """
    if edge not in ("refuse", "missing"):
        raise ValueError(f"edge must be 'refuse' or 'missing', not {edge!r}")
    o = options or LightningOptions()
    lm = _libm(libm)
    f = source if isinstance(source, LightningFile) else read_ob_lightning(source)
    nx, ny, nz = np.asarray(xb["t"]).shape
    height, coff = f.height, f.coff
    nlev = f.nlevels
    if nlev > nz:
        raise ValueError(f"the lightning file has {nlev} levels, the first guess {nz}: WRFDA indexes the model "
                         "levels by the file's")
    ids, ide, jds, jde = 1, proj.ide, 1, proj.jde
    its, ite, jts, jte = ids, ide, jds, jde
    if (ide, jde) != (nx, ny):
        raise ValueError(f"the projection is {ide}x{jde}, the background {nx}x{ny}")
    info = {k: [] for k in ("name", "platform", "id", "date", "lat", "lon", "elv", "x", "y", "i", "j", "dx", "dy",
                            "dxm", "dym", "proc_domain", "obs_global_index", "levels")}
    fields = {v: ([], [], []) for v in FIELDS}
    coords = {"height": []}
    ntotal = 0
    for r in f.reports:
        ntotal += 1
        x, y = proj.llxy(r.lat, r.lon)
        i, dxx, dxm = _togrid(x, its - 2, ite + 2)
        j, dyy, dym = _togrid(y, jts - 2, jte + 2)
        if int(x) < ids or int(x) > ide or int(y) < jds or int(y) > jde:
            continue   # outside_all
        if i < ids or i >= ide or j < jds or j >= jde or i < its - 1 or i > ite or j < jts - 1 or j > jte:
            continue   # outside
        rate = r.flashrate
        wmax = _wmax(rate, o.min_flashrate)
        terr = float(xb["terr"][i - 1, j - 1])
        zlcl = 125.0 * (float(xb["t"][i - 1, j - 1, 0]) - _td1(xb, i, j, lm)) + terr
        zlcl = max(terr + 1000.0, zlcl)
        zlcl = min(3000.0, zlcl)
        use_div = o.use_div and rate >= o.min_flashrate
        if use_div and (i + 2 > nx or j + 2 > ny):
            if edge == "refuse":
                raise ValueError(_edge_message(r.lat, r.lon, i, j, nx, ny))
            use_div = False
        for k in range(nlev):
            if rate >= o.min_flashrate and k > 0:
                w = wmax * coff[k]
                fw = (w, 0, max(1.0, 0.20 * abs(w)))
                d = -wmax * (coff[k] - coff[k - 1]) / (height[k] - height[k - 1])
                fd = (d, 0 if use_div else MISSING_DATA, max(0.0001, 0.20 * abs(d)))
            else:
                fw = fd = (MISSING_R, MISSING_DATA, MISSING_R)
            if rate >= 10.0 and r.rh_indicator > -1 and zlcl <= height[k] <= 15000:
                q = 0.01 * (2 * r.rh_indicator + o.lightning_min_rh) * float(xb["qs"][i - 1, j - 1, k])
                fq = (q, 0, max(0.001, 0.20 * q))
            else:
                fq = (MISSING_R, MISSING_DATA, MISSING_R)
            for v, val, use in (("w", fw, o.use_w), ("div", fd, o.use_div), ("qv", fq, o.use_qv)):
                if not use:
                    val = (val[0], MISSING_DATA, val[2])
                for a, b in zip(fields[v], val):
                    a.append(b)
            coords["height"].append(float(height[k]))
        nlocal = len(info["levels"]) + 1
        for k, v in (("name", r.platform), ("platform", r.platform), ("id", r.id), ("date", r.date),
                     ("lat", r.lat), ("lon", r.lon), ("elv", r.elv), ("x", x), ("y", y), ("i", i), ("j", j),
                     ("dx", dxx), ("dy", dyy), ("dxm", dxm), ("dym", dym),
                     ("proc_domain", its <= i <= ite and jts <= j <= jte),
                     ("obs_global_index", nlocal), ("levels", nlev)):
            info[k].append(v)
    inf = {}
    for k, v in info.items():
        if k in ("name", "platform", "id", "date"):
            inf[k] = np.asarray(v, dtype=str) if v else np.zeros(0, dtype="U1")
        elif k in ("i", "j", "obs_global_index", "levels"):
            inf[k] = np.asarray(v, dtype=np.int64)
        elif k == "proc_domain":
            inf[k] = np.asarray(v, dtype=bool)
        else:
            inf[k] = np.asarray(v, dtype=np.float64)
    flds = {v: Field(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.int64), np.asarray(c, dtype=np.float64))
            for v, (a, b, c) in fields.items()}
    t = ObsType("lightning", inf, {"height": np.asarray(coords["height"], dtype=np.float64)}, flds)
    return WrfdaObs(types={"lightning": t}, ntotal={"lightning": ntotal}, analysis_minutes=0.0)


def _edge_message(lat, lon, i, j, nx, ny) -> str:
    return (f"lightning report at {lat}, {lon} (i={i}, j={j}): its divergence stencil leaves the {nx}x{ny} domain "
            "(WRFDA reads its halo there); drop reports within two points of the east and north edges")


def check_edges(obs: WrfdaObs, xb: dict) -> None:
    """Refuse a report that uses a divergence whose stencil leaves the domain (``multi_inc = 2``: the use is
    stage 1's, known once its files are read)."""
    nx, ny = np.asarray(xb["t"]).shape[:2]
    t = obs.types["lightning"]
    for r in range(t.nlocal):
        i, j = int(t.info["i"][r]), int(t.info["j"][r])
        if (i + 2 > nx or j + 2 > ny) and (t.fields["div"].qc[t.offsets[r]:t.offsets[r + 1]] >= 0).any():
            raise ValueError(_edge_message(float(t.info["lat"][r]), float(t.info["lon"][r]), i, j, nx, ny))


def lightning_obs_fgat(sources: Sequence, proj, xb: dict, **kw) -> WrfdaObs:
    """``ob01.lightning`` .. ``obNN.lightning``, one per slot, joined with cumulative ``plocal`` (see the
    module docstring for how WRFDA differs).  ``xb`` is the analysis-time background, as in WRFDA."""
    from . import fgat as fm

    if len(sources) < 2:
        raise ValueError("FGAT needs at least two lightning files (ob01.lightning, ob02.lightning, ...)")
    parts = [lightning_obs(s, proj, xb, **kw) for s in sources]
    out = fm.concat(parts)
    out.ntotal = {"lightning": sum(p.ntotal["lightning"] for p in parts)}
    return out


# --------------------------------------------------------------------------- innovations
def _div(u, v, mf, ds, i, j, dx, dy, dxm, dym, nx, ny):
    """``da_div_profile`` (``_tl``) on every level at once: ``u``, ``v`` ``(nx, ny, nz)`` mass points."""
    if i == 1:
        i = 2
    if i == nx:
        i = nx - 1
    if j == 1:
        j = 2
    if j == ny:
        j = ny - 1
    dm = {}
    for ii in (i, i + 1):
        for jj in (j, j + 1):
            a, b = ii - 1, jj - 1
            coeff = mf[a, b] * mf[a, b] * 0.5 / ds
            dm[ii - i, jj - j] = (u[a + 1, b] / mf[a + 1, b] - u[a - 1, b] / mf[a - 1, b]
                                  + v[a, b + 1] / mf[a, b + 1] - v[a, b - 1] / mf[a, b - 1]) * coeff
    return dym * (dxm * dm[0, 0] + dx * dm[1, 0]) + dy * (dxm * dm[0, 1] + dx * dm[1, 1])


def _div_adj(gu, gv, mf, ds, i, j, dx, dy, dxm, dym, nx, ny, a_div):
    """``da_div_profile_adj`` on every level at once (``a_div`` per level)."""
    if i == 1:
        i = 2
    if i == nx:
        i = nx - 1
    if j == 1:
        j = 2
    if j == ny:
        j = ny - 1
    adm = {(0, 0): dym * dxm * a_div, (1, 0): dym * dx * a_div, (0, 1): dy * dxm * a_div, (1, 1): dy * dx * a_div}
    for ii in (i, i + 1):
        for jj in (j, j + 1):
            a, b = ii - 1, jj - 1
            coeff = mf[a, b] * mf[a, b] * 0.5 / ds
            m = adm[ii - i, jj - j]
            gu[a + 1, b] = gu[a + 1, b] + m / mf[a + 1, b] * coeff
            gu[a - 1, b] = gu[a - 1, b] - m / mf[a - 1, b] * coeff
            gv[a, b + 1] = gv[a, b + 1] + m / mf[a, b + 1] * coeff
            gv[a, b - 1] = gv[a, b - 1] - m / mf[a, b - 1] * coeff


def innovations(obs: WrfdaObs, xb: dict, *, options: LightningOptions | None = None) -> WrfdaObs:
    """``da_get_innov_vector_lightning`` (first outer loop) and ``da_check_max_iv_lightning``.

    ``obs`` is :func:`lightning_obs`'s output; ``xb`` the slot's background (``w`` ``(nx, ny, nz+1)``,
    ``u v q`` ``(nx, ny, nz)``, ``map_factor``, ``ds``).  Returns a copy whose fields hold ``(O-B, qc,
    error)``.
    """
    import copy

    o = options or LightningOptions()
    iv = copy.deepcopy(obs)
    t = iv.types["lightning"]
    ob = {v: obs.types["lightning"].fields[v].inv for v in FIELDS}
    xw = np.asarray(xb["w"], dtype=np.float64)
    xu, xv, xq = (np.asarray(xb[k], dtype=np.float64) for k in ("u", "v", "q"))
    mf = np.asarray(xb["map_factor"], dtype=np.float64)
    ds = float(xb["ds"])
    nx, ny, nz = xu.shape
    off = t.offsets
    for n in range(t.nlocal):
        nl = int(t.info["levels"][n])
        if nl < 1:
            continue
        i, j = int(t.info["i"][n]), int(t.info["j"][n])
        dx, dy, dxm, dym = (float(t.info[k][n]) for k in ("dx", "dy", "dxm", "dym"))
        rows = np.arange(off[n], off[n] + nl)
        ks = np.arange(nl)
        for v in FIELDS:
            t.fields[v].inv[rows] = 0.0
        a, b = i - 1, j - 1
        # w: dym*(dxm*w(i,j,k)+dx*w(i+1,j,k))+dy*(dxm*w(i,j+1,k)+dx*w(i+1,j+1,k))
        f = t.fields["w"]
        sel = (ob["w"][rows] > MISSING_R) & (f.qc[rows] >= 0)
        if sel.any():
            wb = dym * (dxm * xw[a, b, ks] + dx * xw[a + 1, b, ks]) + dy * (dxm * xw[a, b + 1, ks]
                                                                         + dx * xw[a + 1, b + 1, ks])
            f.qc[rows[sel]] = 0
            f.inv[rows[sel]] = ob["w"][rows][sel] - wb[sel]
        f = t.fields["div"]
        sel = (ob["div"][rows] > MISSING_R) & (f.qc[rows] >= 0)
        if sel.any():
            db = _div(xu[:, :, :nl], xv[:, :, :nl], mf, ds, i, j, dx, dy, dxm, dym, nx, ny)
            f.qc[rows[sel]] = 0
            f.inv[rows[sel]] = ob["div"][rows][sel] - db[sel]
        f = t.fields["qv"]
        sel = (ob["qv"][rows] > MISSING_R) & (f.qc[rows] >= 0)
        if sel.any():
            f.inv[rows[sel]] = np.maximum(0.0, ob["qv"][rows][sel] - xq[a, b, ks][sel])
    if o.check_max_iv:
        for v, mx in (("w", o.max_error_lda_w), ("div", o.max_error_lda_div), ("qv", o.max_error_lda_qv)):
            f = t.fields[v]
            chk = f.qc >= 0
            failed = chk & (np.abs(f.inv) > f.error * mx)
            f.qc[failed] = FAILS_ERROR_MAX
            f.inv[failed] = 0.0
    return iv


def innovations_fgat(obs: WrfdaObs, xbs: Sequence[dict], **kw) -> WrfdaObs:
    """Each slot's reports against its own background, joined in slot order (``plocal`` kept)."""
    from . import fgat as fm

    nt = len(obs.plocal["lightning"]) - 1
    if len(xbs) != nt:
        raise ValueError(f"{nt} lightning slots but {len(xbs)} first guesses")
    out = fm.concat([innovations(fm.slot(obs, n), xbs[n], **kw) for n in range(nt)])
    out.ntotal = dict(obs.ntotal)
    return out


# --------------------------------------------------------------------------- H' and H'^T
class LightningTerm:
    """``da_transform_xtoy_lightning`` and its adjoint as a :class:`~woof.da.var.cost.ObsTerm`.

    ``iv`` is :func:`innovations`' output, ``xb`` the background ``H'`` is linearised about (``t``, ``q``,
    ``map_factor``, ``ds``).  ``y`` is ``w`` over every report's levels, then ``div``, then ``qv``.  ``mask``
    is ``qc >= 0`` from level 2 up (WRFDA's ``Jo`` and gradient loops start at ``k = 2``); :meth:`jo_split`
    is ``da_jo_and_grady_lightning``'s three sums over the ``proc_domain`` reports.  ``x`` may carry ``w``
    ``(nx, ny, nz+1)`` (4D-Var's slot increment); without it ``xa%w`` is zero, as in WRFDA's 3D-Var.
    :meth:`ad` returns ``w`` only when ``with_w`` (4D-Var).
    """

    kind = "lightning"

    def __init__(self, iv: WrfdaObs, xb: dict, *, with_w: bool = False):
        t = iv.types["lightning"]
        self.t = t
        self.with_w = with_w
        self.xb_t = np.asarray(xb["t"], dtype=np.float64)
        self.xb_q = np.asarray(xb["q"], dtype=np.float64)
        self.mf = np.asarray(xb["map_factor"], dtype=np.float64)
        self.ds = float(xb["ds"])
        self.shape = self.xb_t.shape
        self.m = len(t.fields["w"])
        lev = np.concatenate([np.arange(1, int(n) + 1) for n in t.info["levels"]]) if t.nlocal else np.zeros(0, int)
        self.level = lev.astype(np.int64)
        self.qc = {v: t.fields[v].qc.copy() for v in FIELDS}
        self.d = np.concatenate([t.fields[v].inv for v in FIELDS]).astype(np.float64)
        self.err = np.concatenate([t.fields[v].error for v in FIELDS]).astype(np.float64)
        up = self.level >= 2
        self.mask = np.concatenate([(self.qc[v] >= 0) & up for v in FIELDS])
        pd = np.repeat(np.asarray(t.info["proc_domain"], dtype=bool), t.info["levels"]) & up
        rows = np.flatnonzero(pd)
        self._groups = [("lightning", [(v, n * self.m + rows) for n, v in enumerate(FIELDS)])] if t.nlocal else []
        # the qv operator's temperature coefficient, per row: 17.67*243.5/(t+243.5)**2.0 * xb%q
        self._reports = []
        off = t.offsets
        for n in range(t.nlocal):
            i, j = int(t.info["i"][n]), int(t.info["j"][n])
            nl = int(t.info["levels"][n])
            ks = np.arange(nl)
            tb = self.xb_t[i - 1, j - 1, ks]
            cq = dlnqs_dt(tb) * self.xb_q[i - 1, j - 1, ks]
            self._reports.append((i, j, tuple(float(t.info[k][n]) for k in ("dx", "dy", "dxm", "dym")),
                                  slice(int(off[n]), int(off[n]) + nl), ks, cq))

    @property
    def size(self) -> int:
        return self.d.size

    def jo_split(self):
        return self._groups

    def tl(self, x: dict):
        nx, ny, nz = self.shape
        xu, xv, xt, xq = (np.asarray(_host(x[k]), dtype=np.float64) for k in ("u", "v", "t", "q"))
        xw = np.asarray(_host(x["w"]), dtype=np.float64) if "w" in x else None
        y = np.zeros(3 * self.m)
        yw, yd, yq = y[:self.m], y[self.m:2 * self.m], y[2 * self.m:]
        for i, j, (dx, dy, dxm, dym), sl, ks, cq in self._reports:
            a, b = i - 1, j - 1
            ok = self.qc["w"][sl] != MISSING_DATA
            if xw is not None:
                yw[sl] = np.where(ok, xw[a, b, ks], 0.0)
            ok = self.qc["div"][sl] != MISSING_DATA
            if ok.any():
                nl = sl.stop - sl.start
                yd[sl] = np.where(ok, _div(xu[:, :, :nl], xv[:, :, :nl], self.mf, self.ds, i, j, dx, dy, dxm, dym,
                                           nx, ny), 0.0)
            ok = self.qc["qv"][sl] != MISSING_DATA
            yq[sl] = np.where(ok, xq[a, b, ks] + cq * xt[a, b, ks], 0.0)
        return y

    def ad(self, y) -> dict:
        nx, ny, nz = self.shape
        y = np.asarray(_host(y), dtype=np.float64)
        g = {k: np.zeros((nx, ny, nz)) for k in ("u", "v", "t", "q")}
        gw = np.zeros((nx, ny, nz + 1))
        yw, yd, yq = y[:self.m], y[self.m:2 * self.m], y[2 * self.m:]
        for i, j, (dx, dy, dxm, dym), sl, ks, cq in self._reports:
            a, b = i - 1, j - 1
            ok = self.qc["w"][sl] != MISSING_DATA
            gw[a, b, ks[ok]] = gw[a, b, ks[ok]] + yw[sl][ok]
            ok = self.qc["div"][sl] != MISSING_DATA
            if ok.any():
                nl = sl.stop - sl.start
                ad = np.where(ok, yd[sl], 0.0)
                gu, gv = g["u"][:, :, :nl], g["v"][:, :, :nl]
                # levels without an observation add +-0.0, which leaves the words unchanged
                _div_adj(gu, gv, self.mf, self.ds, i, j, dx, dy, dxm, dym, nx, ny, ad)
            ok = self.qc["qv"][sl] != MISSING_DATA
            kk = ks[ok]
            g["q"][a, b, kk] = g["q"][a, b, kk] + yq[sl][ok]
            g["t"][a, b, kk] = g["t"][a, b, kk] + cq[ok] * yq[sl][ok]
        g["psfc"] = np.zeros((nx, ny))
        g["p"] = np.zeros((nx, ny, nz))
        g["rho"] = np.zeros((nx, ny, nz))
        if self.with_w:
            g["w"] = gw
        return g


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


# --------------------------------------------------------------------------- flashes -> reports
def default_w_profile(height: np.ndarray, *, base: float = 1000.0, top: float = 15000.0) -> np.ndarray:
    """woof's default ``coff``: a half sine from ``base`` to ``top`` metres (zero outside), peak 1 mid-way.

    WRFDA ships no profile (it is part of the observation file).  This is a generic convective updraft
    shape; pass your own (e.g. a composite of the model's convective ``w``) to :func:`flashes_to_reports`.
    """
    h = np.asarray(height, dtype=np.float64)
    out = np.sin(np.pi * (h - base) / (top - base))
    return np.where((h > base) & (h < top), out, 0.0)


def flashes_to_reports(flashes, grid, start, end, *, reference_area_km2: float | None = None,
                       reference_seconds: float | None = None, unit_product: str | None = None,
                       aggregate: int = 1, min_rate: float = 0.0,
                       rh_indicator: int = 0, edge: int = 3, date: str | None = None) -> list:
    """One :class:`LightningReport` per mass cell of ``grid`` with flashes in ``[start, end)``.

    ``flashes`` is :class:`woof.obs.lightning.Flashes` (e.g. ``read_flashes``'s output), ``grid`` a
    :class:`woof.obs.lightning.WrfGrid` of the first guess.  The flash rate is
    :func:`woof.obs.lightning.grid_flashes`'s (flashes per ``reference_area_km2`` per ``reference_seconds``,
    block-aggregated over ``aggregate`` cells).  WRFDA does not fix the unit its ``min_flashrate`` bins are
    compared with, so the default is the unit of the flashes' own product
    (:data:`woof.obs.lightning.FLASH_RATE_UNITS`; a generic table with no product is refused).
    ``unit_product="wrfda"`` selects WRFDA's convention (81 km2, 1800 s); explicit ``reference_*`` values
    override both.  Cells with a rate above ``min_rate`` become reports at
    the cell's centre; cells within ``edge`` points of the grid's edges are dropped (WRFDA's divergence
    stencil needs two).  ``rh_indicator`` (or ``-1``: no ``qv``) applies to every report.  ``date``
    defaults to the bin's middle.
    """
    from woof.obs.lightning import grid_flashes

    g = grid_flashes(flashes, grid, start, end, aggregate=aggregate, reference_area_km2=reference_area_km2,
                     reference_seconds=reference_seconds,
                     unit_product=unit_product)
    if date is None:
        mid = g.start + (g.end - g.start) // 2
        date = str(mid.astype("datetime64[s]")).replace("T", "_")
    ny, nx = g.rate.shape
    reports = []
    for jj, ii in zip(*np.nonzero(g.count > 0 if aggregate == 1 else g.rate > 0)):
        if ii < edge or jj < edge or ii >= nx - edge or jj >= ny - edge:
            continue
        rate = float(g.rate[jj, ii])
        if rate <= min_rate:
            continue
        reports.append(LightningReport(date=date, lat=float(grid.lat[jj, ii]), lon=float(grid.lon[jj, ii]),
                                       flashrate=rate, rh_indicator=rh_indicator, id=f"{len(reports) % 100000:05d}"))
    return reports


def level_table(xb: dict, *, base: float = 1000.0, top: float = 15000.0):
    """``(height, coff)`` for a lightning file on ``xb``'s grid: the domain-mean mass-level height and
    :func:`default_w_profile`, one row per model level (WRFDA indexes the model levels by the file's rows)."""
    h = np.asarray(xb["h"], dtype=np.float64)
    height = h.reshape(-1, h.shape[2]).mean(axis=0)
    return height, default_w_profile(height, base=base, top=top)


def lightning_slots(flashes, grid, xb: dict, start, end, nslots: int = 1, *, w_base: float = 1000.0,
                    w_top: float = 15000.0, **kw) -> list:
    """A flash list as WRFDA lightning files: one (``ob.lightning``) or one per FGAT/4D-Var slot
    (``ob01.lightning`` ..).

    ``[start, end)`` is the window; with ``nslots > 1`` slot ``n`` sits at ``start + (n-1) (end - start) /
    (nslots - 1)`` (WRFDA's slot times) and takes the flashes within half a slot interval of it, clipped to
    the window; each report's date is its slot's time.  With one slot the date is the window's middle.
    ``kw`` goes to :func:`flashes_to_reports`.  Returns :class:`LightningFile` per slot.
    """
    from woof.obs.lightning import _utc64

    t0, t1 = _utc64(start), _utc64(end)
    if not t1 > t0:
        raise ValueError("the lightning window must have end > start")
    if nslots < 1:
        raise ValueError("nslots must be at least 1")
    height, coff = level_table(xb, base=w_base, top=w_top)
    if tuple(np.asarray(grid.lat).shape) != tuple(np.asarray(xb["h"]).shape[1::-1]):
        raise ValueError(f"the flash grid is {np.asarray(grid.lat).shape}, the first guess "
                         f"{np.asarray(xb['h']).shape[1::-1]} (ny, nx)")

    def stamp(t):
        return str(np.datetime64(t, "s")).replace("T", "_")

    out = []
    if nslots == 1:
        bins = [(t0, t1, None)]
    else:
        span, m = (t1 - t0).astype(np.int64), nslots - 1
        unit = (t1 - t0) // span
        # each boundary once, shared by the slots on either side (no flash falls between slots)
        edges = [t0] + [t0 + unit * ((2 * n - 1) * span // (2 * m)) for n in range(1, nslots)] + [t1]
        bins = [(edges[n], edges[n + 1], stamp(t0 + unit * (n * span // m))) for n in range(nslots)]
    for a, b, date in bins:
        reports = flashes_to_reports(flashes, grid, a, b, date=date, **kw) if b > a else []
        info = [f"woof var-lightning-obs: flashes in [{stamp(a)}, {stamp(b)})"]
        out.append(LightningFile(height, coff, reports, info))
    return out
