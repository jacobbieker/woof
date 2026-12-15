"""European 2-D radar composites for the 4dvar engine's composite-reflectivity term (fork; "RDA anywhere", item A10).

``woof rda build-composite`` writes the file the engine's composite term reads
(``composite_dbz_<source>_<t0>.npz``, :mod:`woof_rda.engines.fourdvar.composite_dbz_gpu`) from the radar composites
in the Source Cooperative ``bkr/precipradar`` Icechunk stores (anonymous, read-only; a local mirror through
``$WOOF_PRECIPRADAR_ROOT``).  What the stores hold was probed on 2026-12-15:

* ``opera_dbz`` (``--source opera``): the EUMETNET OPERA maximum-reflectivity composite (CIRRUS, Meteo-France;
  ODIM ``DBZH``), 1 km on a 3800 x 4400 ellipsoidal LAEA grid, every 5 minutes, 2025-01-01 to 2026-11-11.  The
  product sheet (OPERA Max Reflectivity, ed. 2.0, 2024) defines each pixel as the maximum of every contributing
  radar's single-scan reflectivity at that place over [NT - 10 min, NT]: the model counterpart is the column
  maximum.  The store was written through earth2studio, which maps OPERA's two sentinels, ``nodata`` (no radar)
  and ``undetect`` (observed, no echo), both to NaN.  So "observed and empty" is rebuilt from a footprint: a NaN
  pixel counts as no echo when it held a value in any hourly frame of the preceding ``--footprint-hours`` (24 by
  default; several networks send their clear-air noise, about -32 to 5 dBZ, which lights their footprint).  A
  radar that stopped within that span would read as no echo there; the receipt says which basis was used.  The
  sheet notes that low values are not filtered everywhere, so values below ``--noise-dbz`` count as no echo.
* ``norway_radar`` (``--source norway``): MET Norway's Nordic composite (33 Norwegian, Swedish and Finnish radars),
  ``equivalent_reflectivity_factor`` in dBZ, 1 km Lambert conformal, every 5 minutes, 2020-11-12 to 2020-11-18 and
  2023-02 to now, with per-pixel ``no_data``, beam-blocking and clutter flags.  Pixels flagged ``no_data``,
  ``blocked_data`` or any clutter class are unobserved; a NaN in an observed pixel is no echo.  The composite takes
  each pixel from the lowest usable elevation, so the model counterpart is the maximum below
  :data:`LOW_LEVEL_TOP_M` metres above ground.
* ``uk_radar`` (``--source uk``): the Met Office surface rain-rate composite (mm/h, 1 km British transverse
  Mercator, every 15 minutes, 2026-09-30 to now).  It is not a reflectivity product: rain rate is turned back into
  dBZ with the Marshall-Palmer relation the composite is built with, Z = 200 R^1.6, and 0 mm/h is no echo.  The
  surface product is corrected to the ground, so the counterpart is the low-level maximum and the term adds
  :data:`UK_EXTRA_SIGMA_DBZ` to its error in quadrature.
* ``fmi`` and ``sweden`` are refused by name: ``fmi_radar.icechunk`` holds no data (its only snapshot is the empty
  initial commit) and ``fmi_radar_precipitation.icechunk`` holds 1, 12 and 24 hour accumulations, not
  reflectivity; ``sweden/`` is one 14.9 GB HDF5 file, not a time-indexed composite.  Finland's and Sweden's radars
  are in the Nordic composite (``--source norway``).

``--source auto`` tries OPERA (the product the column-maximum operator matches exactly), then the Nordic, then the
UK composite, and takes the first with a frame in the window that observes at least ``--min-area-coverage`` of the
area.  Each slot is the frame nearest ``t0 - window .. t0`` on the composite's cadence, within half a cadence.

The file is on the engine's conventions: 5-minute (UK: 15-minute) slots (``slot_epoch``), a regular latitude /
longitude grid (``lat_centers``, ``lon_centers``, ``--dx-deg``) over the area, ``dbz`` (the mean of the composite
pixels in a cell in linear Z, no-echo pixels counting as 0 dBZ; NaN where the composite observes less than
``--min-coverage`` of the cell), ``no_echo`` (observed and every pixel below ``--noise-dbz``), ``coverage`` (the
observed fraction) and the source's product definition (``operator``, ``operator_top_m_agl``,
``extra_sigma_dbz``).
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import MissingDataError, RefusedInputError

BUCKET = "us-west-2.opendata.source.coop"
PREFIX = "bkr/precipradar"
ROOT_ENV = "WOOF_PRECIPRADAR_ROOT"
SCHEMA = "woof-rda.composite-dbz/v1"
#: The low-level products' counterpart: the model's maximum below this height above ground (m).  At 200 km a
#: 0.5 degree lowest scan is about 3 km above the radar.
LOW_LEVEL_TOP_M = 3000.0
#: Marshall-Palmer, the Met Office composite's Z-R relation: Z = A R^B (Z in mm^6 m^-3, R in mm/h).
UK_ZR_A, UK_ZR_B = 200.0, 1.6
#: Error (dBZ) the UK term adds in quadrature: reflectivity recovered from a ground-corrected rain rate.
UK_EXTRA_SIGMA_DBZ = 2.0
NOISE_DBZ = 5.0
DX_DEG = 0.02
MIN_COVERAGE = 0.5
MIN_AREA_COVERAGE = 0.05
FOOTPRINT_HOURS = 24
AUTO_ORDER = ("opera", "norway", "uk")


@dataclass(frozen=True)
class Source:
    """One composite (module docstring)."""

    key: str
    label: str
    store: Optional[str]
    variable: Optional[str]
    crs: Optional[str]
    cadence_s: float
    product: str
    operator: str                     # column_max | low_level_max
    top_m_agl: float                  # NaN for column_max
    extra_sigma_dbz: float
    no_echo_basis: str
    span: str                         # as probed 2026-12-15; the builder reads the store's time axis
    #: grid extent in projection metres (x0, x1, y0, y1), for `woof rda coverage`
    extent_m: Tuple[float, float, float, float]
    xy_in_km_index: bool = False      # OPERA's x, y are pixel indices (x east, y south from the top-left corner)
    refusal: Optional[str] = None


SOURCES: Dict[str, Source] = {
    "opera": Source(
        "opera", "EUMETNET OPERA maximum-reflectivity composite", "opera_dbz", "base_reflectivity",
        "+proj=laea +lat_0=55.0 +lon_0=10.0 +x_0=1950000.0 +y_0=-2100000.0 +ellps=WGS84", 300.0,
        "OPERA CIRRUS DBZH maximum reflectivity: the maximum of every contributing single-scan reflectivity over "
        "[NT - 10 min, NT], 1 km, 5 min (OPERA Max Reflectivity product sheet ed. 2.0, 2024)",
        "column_max", float("nan"), 0.0,
        "footprint: the store maps OPERA's nodata and undetect both to NaN; a NaN pixel is no echo where it held a "
        "value in an hourly frame of the preceding footprint hours",
        "2025-01-01 to 2026-11-11", (0.0, 3.8e6, -4.4e6, 0.0), xy_in_km_index=True),
    "norway": Source(
        "norway", "MET Norway Nordic radar composite (Norway, Sweden, Finland)", "norway_radar", "radar_reflectivity",
        "+proj=lcc +lat_0=63 +lon_0=15 +lat_1=63 +lat_2=63 +no_defs +R=6.371e+06", 300.0,
        "MET Norway Nordic composite equivalent_reflectivity_factor from the lowest usable elevation, 1 km, 5 min",
        "low_level_max", LOW_LEVEL_TOP_M, 0.0,
        "flags: no_data, blocked_data and clutter pixels are unobserved; NaN in an observed pixel is no echo",
        "2020-11-12 to 2020-11-18 and 2023-02 to now", (-796500.0, 897500.0, -1008500.0, 1125500.0)),
    "uk": Source(
        "uk", "Met Office UK rain-rate composite", "uk_radar", "radar_rainfall_rate_composite",
        "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.999601 +x_0=400000 +y_0=-100000 +ellps=airy +units=m", 900.0,
        "Met Office surface rain-rate composite (mm/h), 1 km, 15 min, as dBZ through Z = 200 R^1.6",
        "low_level_max", LOW_LEVEL_TOP_M, UK_EXTRA_SIGMA_DBZ,
        "values: 0 mm/h is no echo, NaN is no radar",
        "2026-09-30 to now", (-404998.6, 1320001.4, -625001.4, 1549998.6)),
    "fmi": Source(
        "fmi", "FMI composite", None, None, None, 300.0, "", "column_max", float("nan"), 0.0, "", "none", (0, 0, 0, 0),
        refusal=("NO FMI COMPOSITE: bkr/precipradar/fmi_radar.icechunk holds no data (its only snapshot is the empty "
                 "initial commit) and fmi_radar_precipitation.icechunk holds 1, 12 and 24 h accumulations, not "
                 "reflectivity; Finland's radars are in the Nordic composite (--source norway)")),
    "sweden": Source(
        "sweden", "SMHI composite", None, None, None, 300.0, "", "column_max", float("nan"), 0.0, "", "none",
        (0, 0, 0, 0),
        refusal=("NO SWEDEN COMPOSITE: bkr/precipradar/sweden is one 14.9 GB HDF5 file (data3_500k.h5), not a "
                 "time-indexed composite store; Sweden's radars are in the Nordic composite (--source norway)")),
}
SOURCE_KEYS = ("auto",) + tuple(SOURCES)


def default_root() -> str:
    """``$WOOF_PRECIPRADAR_ROOT`` (a local directory mirroring ``bkr/precipradar``) or the public bucket."""
    return os.environ.get(ROOT_ENV) or f"s3://{BUCKET}/{PREFIX}"


# --------------------------------------------------------------------------- the three grids' projections
# numpy (woof_rda takes no projection library); tests/test_composite.py checks them against PROJ where installed.
_WGS84 = (6378137.0, 1.0 / 298.257223563)
_AIRY_A, _AIRY_B = 6377563.396, 6356256.909


def _wrap(dlon: np.ndarray) -> np.ndarray:
    return (dlon + 180.0) % 360.0 - 180.0


def _lcc_sphere(lon, lat, inverse: bool, *, lat1=63.0, lon0=15.0, r=6.371e6):
    """Lambert conformal conic on a sphere, one standard parallel which is also the origin (the Nordic grid)."""
    p1 = math.radians(lat1)
    n = math.sin(p1)
    f = math.cos(p1) * math.tan(math.pi / 4 + p1 / 2) ** n / n
    rho0 = r * f / math.tan(math.pi / 4 + p1 / 2) ** n
    if not inverse:
        la = np.radians(np.clip(lat, -89.999, 89.999))
        rho = r * f / np.tan(np.pi / 4 + la / 2) ** n
        th = n * np.radians(_wrap(np.asarray(lon, np.float64) - lon0))
        return rho * np.sin(th), rho0 - rho * np.cos(th)
    x, y = np.asarray(lon, np.float64), np.asarray(lat, np.float64)
    rho = np.hypot(x, rho0 - y)
    th = np.arctan2(x, rho0 - y)
    return lon0 + np.degrees(th / n), np.degrees(2 * np.arctan((r * f / rho) ** (1.0 / n)) - np.pi / 2)


def _laea_ellipsoid(lon, lat, inverse: bool, *, lat0=55.0, lon0=10.0, x0=1950000.0, y0=-2100000.0):
    """Lambert azimuthal equal-area on WGS84, oblique (Snyder 1987, eqs. 24-11 to 24-17, 3-18): the OPERA grid."""
    a, fl = _WGS84
    e2 = fl * (2 - fl)
    e = math.sqrt(e2)

    def q(sp):
        return (1 - e2) * (sp / (1 - e2 * sp * sp) - np.log((1 - e * sp) / (1 + e * sp)) / (2 * e))

    qp = float(q(np.float64(1.0)))
    rq = a * math.sqrt(qp / 2)
    p1 = math.radians(lat0)
    b1 = math.asin(float(q(np.float64(math.sin(p1)))) / qp)
    d = a * (math.cos(p1) / math.sqrt(1 - e2 * math.sin(p1) ** 2)) / (rq * math.cos(b1))
    if not inverse:
        b = np.arcsin(np.clip(q(np.sin(np.radians(lat))) / qp, -1.0, 1.0))
        dl = np.radians(_wrap(np.asarray(lon, np.float64) - lon0))
        den = 1 + math.sin(b1) * np.sin(b) + math.cos(b1) * np.cos(b) * np.cos(dl)
        with np.errstate(divide="ignore", invalid="ignore"):
            bb = np.where(den > 1e-9, rq * np.sqrt(2 / np.maximum(den, 1e-12)), np.nan)
        return (x0 + bb * d * np.cos(b) * np.sin(dl),
                y0 + (bb / d) * (math.cos(b1) * np.sin(b) - math.sin(b1) * np.cos(b) * np.cos(dl)))
    x, y = np.asarray(lon, np.float64) - x0, np.asarray(lat, np.float64) - y0
    rho = np.maximum(np.hypot(x / d, d * y), 1e-9)
    ce = 2 * np.arcsin(np.clip(rho / (2 * rq), -1.0, 1.0))
    b = np.arcsin(np.clip(np.cos(ce) * math.sin(b1) + d * y * np.sin(ce) * math.cos(b1) / rho, -1.0, 1.0))
    lam = np.arctan2(x * np.sin(ce), d * rho * math.cos(b1) * np.cos(ce) - d * d * y * math.sin(b1) * np.sin(ce))
    phi = (b + (e2 / 3 + 31 * e2 ** 2 / 180 + 517 * e2 ** 3 / 5040) * np.sin(2 * b)
           + (23 * e2 ** 2 / 360 + 251 * e2 ** 3 / 3780) * np.sin(4 * b) + 761 * e2 ** 3 / 45360 * np.sin(6 * b))
    return _wrap(lon0 + np.degrees(lam)), np.degrees(phi)


def _tmerc_airy(lon, lat, inverse: bool, *, lat0=49.0, lon0=-2.0, k0=0.9996012717, e0=400000.0, n0=-100000.0):
    """Transverse Mercator on the Airy ellipsoid (the Ordnance Survey's series, 'A guide to coordinate systems in
    Great Britain', annex C): the UK grid.  Points more than 20 degrees from the central meridian are not on it."""
    a, b = _AIRY_A, _AIRY_B
    e2 = 1 - b * b / (a * a)
    n = (a - b) / (a + b)
    p0, l0 = math.radians(lat0), math.radians(lon0)

    def merid(p):
        dp, sp = p - p0, p + p0
        return b * k0 * ((1 + n + 1.25 * n ** 2 + 1.25 * n ** 3) * dp
                         - (3 * n + 3 * n ** 2 + 21 / 8 * n ** 3) * np.sin(dp) * np.cos(sp)
                         + (15 / 8 * n ** 2 + 15 / 8 * n ** 3) * np.sin(2 * dp) * np.cos(2 * sp)
                         - 35 / 24 * n ** 3 * np.sin(3 * dp) * np.cos(3 * sp))

    def radii(p):
        s2 = 1 - e2 * np.sin(p) ** 2
        nu = a * k0 / np.sqrt(s2)
        rho = a * k0 * (1 - e2) / s2 ** 1.5
        return nu, rho, nu / rho - 1

    if not inverse:
        dlon = _wrap(np.asarray(lon, np.float64) - lon0)
        p = np.radians(np.asarray(lat, np.float64))
        L = np.radians(dlon)
        nu, rho, eta2 = radii(p)
        sp, cp_, tp = np.sin(p), np.cos(p), np.tan(p)
        north = (merid(p) + n0 + nu / 2 * sp * cp_ * L ** 2
                 + nu / 24 * sp * cp_ ** 3 * (5 - tp ** 2 + 9 * eta2) * L ** 4
                 + nu / 720 * sp * cp_ ** 5 * (61 - 58 * tp ** 2 + tp ** 4) * L ** 6)
        east = (e0 + nu * cp_ * L + nu / 6 * cp_ ** 3 * (nu / rho - tp ** 2) * L ** 3
                + nu / 120 * cp_ ** 5 * (5 - 18 * tp ** 2 + tp ** 4 + 14 * eta2 - 58 * tp ** 2 * eta2) * L ** 5)
        off = np.abs(dlon) > 20.0
        return np.where(off, np.nan, east), np.where(off, np.nan, north)
    E, N = np.asarray(lon, np.float64), np.asarray(lat, np.float64)
    p = (N - n0) / (a * k0) + p0
    for _ in range(20):
        p = p + (N - n0 - merid(p)) / (a * k0)
    nu, rho, eta2 = radii(p)
    t, sec, de = np.tan(p), 1 / np.cos(p), E - e0
    lat_r = (p - t / (2 * rho * nu) * de ** 2
             + t / (24 * rho * nu ** 3) * (5 + 3 * t ** 2 + eta2 - 9 * t ** 2 * eta2) * de ** 4
             - t / (720 * rho * nu ** 5) * (61 + 90 * t ** 2 + 45 * t ** 4) * de ** 6)
    lon_r = (l0 + sec / nu * de - sec / (6 * nu ** 3) * (nu / rho + 2 * t ** 2) * de ** 3
             + sec / (120 * nu ** 5) * (5 + 28 * t ** 2 + 24 * t ** 4) * de ** 5
             - sec / (5040 * nu ** 7) * (61 + 662 * t ** 2 + 1320 * t ** 4 + 720 * t ** 6) * de ** 7)
    return np.degrees(lon_r), np.degrees(lat_r)


_PROJ = {"opera": _laea_ellipsoid, "norway": _lcc_sphere, "uk": _tmerc_airy}


def to_grid(src: Source, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
    """Longitude, latitude (degrees) to the composite's projection metres (``src.crs``)."""
    return _PROJ[src.key](lon, lat, False)


def from_grid(src: Source, x, y) -> Tuple[np.ndarray, np.ndarray]:
    """The composite's projection metres to longitude, latitude (degrees)."""
    return _PROJ[src.key](x, y, True)


def _area_points(bounds_wesn: Tuple[float, float, float, float], n: int = 41) -> Tuple[np.ndarray, np.ndarray]:
    """A lattice over the W,E,S,N window (edges and interior), longitudes in [-180, 180)."""
    w, e, s, n_ = bounds_wesn
    lat, lon = np.meshgrid(np.linspace(s, n_, n), np.linspace(w, e, n), indexing="ij")
    return lat.ravel(), (lon.ravel() + 180.0) % 360.0 - 180.0


def grid_fraction(src: Source, bounds_wesn: Tuple[float, float, float, float]) -> float:
    """The fraction of a lattice over the area that falls inside the composite's grid (``woof rda coverage``)."""
    if src.refusal is not None:
        return 0.0
    lat, lon = _area_points(bounds_wesn, 21)
    x, y = to_grid(src, lon, lat)
    x0, x1, y0, y1 = src.extent_m
    inside = np.isfinite(x) & np.isfinite(y) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return float(inside.mean())


# --------------------------------------------------------------------------- the store
def _open(src: Source, root: Optional[str]) -> Tuple[Any, str]:
    """The newest readable snapshot's arrays of the source's store and its id, through woof's bkr reader."""
    from woof.obs import geo_icechunk as gi

    root = root or default_root()
    try:
        icechunk, _ = gi._require()
        repo = icechunk.Repository.open(gi._storage(src.store, "", root))
        arrays, snap, _written, _depth = gi._open_snapshot(repo, f"precipradar/{src.store}", "time")
    except MissingDataError:
        raise
    except Exception as exc:
        raise MissingDataError(f"{src.label}: cannot open {src.store}.icechunk under {root} "
                               f"({str(exc).splitlines()[0]})") from exc
    return arrays, str(snap)


def _epochs(time_array: Any) -> np.ndarray:
    t = np.asarray(time_array[:], np.float64)
    units = str(dict(getattr(time_array, "attrs", {}) or {}).get("units", "seconds since 1970-01-01"))
    if units.startswith("nanoseconds"):
        t = t / 1e9
    elif units.startswith("milliseconds"):
        t = t / 1e3
    return t


def _frame_index(t: np.ndarray, want: float, tol: float) -> Optional[int]:
    """The index of the frame nearest ``want`` within ``tol`` seconds (the stores' time axes are not sorted)."""
    if t.size == 0:
        return None
    i = int(np.argmin(np.abs(t - want)))
    return i if abs(float(t[i]) - want) <= tol else None


def _xy_metres(src: Source, arrays: Any) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(arrays["x"][:], np.float64)
    y = np.asarray(arrays["y"][:], np.float64)
    if src.xy_in_km_index:        # pixel centres of a 1 km grid whose top-left corner is the projection's origin
        return (x + 0.5) * 1000.0, -(y + 0.5) * 1000.0
    return x, y


def _window(src: Source, x: np.ndarray, y: np.ndarray,
            bounds_wesn: Tuple[float, float, float, float]) -> Tuple[slice, slice]:
    """Row and column slices of the composite grid that hold the area (with one pixel to spare)."""
    lat, lon = _area_points(bounds_wesn)
    px, py = to_grid(src, lon, lat)
    ok = np.isfinite(px) & np.isfinite(py)
    if not ok.any():
        raise MissingDataError(f"OUTSIDE THE {src.key.upper()} COMPOSITE: the area does not project onto its grid")
    dx = float(np.median(np.abs(np.diff(x)))) if x.size > 1 else 1000.0
    dy = float(np.median(np.abs(np.diff(y)))) if y.size > 1 else 1000.0
    cols = np.flatnonzero((x >= px[ok].min() - dx) & (x <= px[ok].max() + dx))
    rows = np.flatnonzero((y >= py[ok].min() - dy) & (y <= py[ok].max() + dy))
    if cols.size == 0 or rows.size == 0:
        raise MissingDataError(f"OUTSIDE THE {src.key.upper()} COMPOSITE ({src.label}): the area lies outside its grid")
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


def _frame_dbz(src: Source, arrays: Any, i: int, rows: slice, cols: slice,
               footprint: Optional[np.ndarray], noise_dbz: float) -> Tuple[np.ndarray, np.ndarray]:
    """(dBZ with NaN for no echo, observed) of frame ``i`` over the window."""
    v = np.asarray(arrays[src.variable][i, rows, cols], np.float32)
    if src.key == "uk":
        observed = np.isfinite(v)
        with np.errstate(divide="ignore", invalid="ignore"):
            dbz = np.where(observed & (v > 0.0), 10.0 * np.log10(UK_ZR_A) + 10.0 * UK_ZR_B * np.log10(v), np.nan)
        return dbz.astype(np.float32), observed
    if src.key == "norway":
        bad = np.zeros(v.shape, bool)
        for flag in ("no_data", "blocked_data", "ground_clutter", "sea_clutter", "other_clutter"):
            if flag in arrays:
                bad |= np.asarray(arrays[flag][i, rows, cols]) == 1
        return np.where(bad, np.nan, v).astype(np.float32), ~bad
    observed = np.isfinite(v) if footprint is None else (np.isfinite(v) | footprint)
    return v, observed


def _footprint(src: Source, arrays: Any, t: np.ndarray, t0_ep: float, hours: int, rows: slice,
               cols: slice) -> Tuple[Optional[np.ndarray], int]:
    """OPERA only: the pixels that held a value in any hourly frame of the preceding ``hours`` (module docstring)."""
    if src.key != "opera" or hours <= 0:
        return None, 0
    fp = None
    n = 0
    for h in range(1, int(hours) + 1):
        i = _frame_index(t, t0_ep - 3600.0 * h, src.cadence_s / 2.0)
        if i is None:
            continue
        lit = np.isfinite(np.asarray(arrays[src.variable][i, rows, cols], np.float32))
        fp = lit if fp is None else (fp | lit)
        n += 1
    return fp, n


def output_grid(bounds_wesn: Tuple[float, float, float, float], dx_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Cell centres of the regular grid over the area: ``dx_deg`` in latitude, about the same distance in longitude
    (``dx_deg / cos(mid latitude)``); longitudes in [W, E] (E may exceed 180 across the 180th meridian)."""
    w, e, s, n = bounds_wesn
    dlon = dx_deg / max(0.2, math.cos(math.radians(0.5 * (s + n))))
    lat_c = np.arange(s + 0.5 * dx_deg, n, dx_deg)
    lon_c = np.arange(w + 0.5 * dlon, e, dlon)
    return lat_c, lon_c


def superob(dbz: np.ndarray, observed: np.ndarray, plat: np.ndarray, plon: np.ndarray, lat_c: np.ndarray,
            lon_c: np.ndarray, *, noise_dbz: float, min_coverage: float) -> Dict[str, np.ndarray]:
    """Composite pixels to the output grid: the mean in linear Z of the observed pixels in a cell (no-echo pixels,
    below ``noise_dbz`` or NaN, count as 0 dBZ: the engine's reflectivity floor), the observed fraction, and
    ``no_echo`` where every observed pixel is below the noise level.  NaN ``dbz`` where coverage < ``min_coverage``."""
    ny, nx = lat_c.size, lon_c.size
    dlat = float(lat_c[1] - lat_c[0]) if ny > 1 else 1.0
    dlon = float(lon_c[1] - lon_c[0]) if nx > 1 else 1.0
    s0 = float(lat_c[0]) - 0.5 * dlat
    w0 = float(lon_c[0]) - 0.5 * dlon
    iy = np.floor((plat.ravel() - s0) / dlat).astype(np.int64)
    ix = np.floor(((plon.ravel() - w0) % 360.0) / dlon).astype(np.int64)
    inside = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
    cell = iy[inside] * nx + ix[inside]
    obs = observed.ravel()[inside]
    v = dbz.ravel()[inside]
    echo = obs & np.isfinite(v) & (v >= noise_dbz)
    z_lin = np.where(echo, np.power(10.0, np.where(echo, v, 0.0) / 10.0), 1.0)
    n_pix = np.bincount(cell, minlength=ny * nx)
    n_obs = np.bincount(cell, weights=obs.astype(np.float64), minlength=ny * nx)
    n_echo = np.bincount(cell, weights=echo.astype(np.float64), minlength=ny * nx)
    sum_z = np.bincount(cell, weights=np.where(obs, z_lin, 0.0), minlength=ny * nx)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = np.where(n_pix > 0, n_obs / np.maximum(n_pix, 1), 0.0)
        valid = (n_obs > 0) & (cov >= float(min_coverage))
        out_dbz = np.where(valid, 10.0 * np.log10(sum_z / np.maximum(n_obs, 1)), np.nan)
    return {"dbz": out_dbz.reshape(ny, nx).astype(np.float32),
            "no_echo": (valid & (n_echo == 0)).reshape(ny, nx),
            "coverage": cov.reshape(ny, nx).astype(np.float32)}


def build_source(src: Source, t0: dt.datetime, bounds_wesn: Tuple[float, float, float, float], window_min: int,
                 out_dir: Path, *, arrays: Any = None, snapshot: str = "", root: Optional[str] = None,
                 dx_deg: float = DX_DEG, noise_dbz: float = NOISE_DBZ, min_coverage: float = MIN_COVERAGE,
                 min_area_coverage: float = MIN_AREA_COVERAGE, footprint_hours: int = FOOTPRINT_HOURS) -> Path:
    """One source's file (module docstring); ``arrays`` is the store's snapshot (tests), opened from ``root``
    otherwise.  Refuses by name when the store has no frame in the window or observes too little of the area."""
    if src.refusal is not None:
        raise MissingDataError(src.refusal)
    if arrays is None:
        arrays, snapshot = _open(src, root)
    t = _epochs(arrays["time"])
    t0_ep = t0.timestamp()
    cad = float(src.cadence_s)
    first = math.ceil((t0_ep - 60.0 * int(window_min)) / cad) * cad
    want = np.arange(first, t0_ep + 1.0, cad)
    picks = [(w, _frame_index(t, float(w), cad / 2.0)) for w in want]
    picks = [(w, i) for w, i in picks if i is not None]
    if not picks:
        raise MissingDataError(
            f"NO {src.key.upper()} COMPOSITE FRAME between {dt.datetime.fromtimestamp(want[0], dt.timezone.utc):%Y-%m-%dT%H:%MZ}"
            f" and {t0:%Y-%m-%dT%H:%MZ} in {src.store}.icechunk (archive {src.span}, as probed 2026-12-15)")
    x, y = _xy_metres(src, arrays)
    rows, cols = _window(src, x, y, bounds_wesn)
    xx, yy = np.meshgrid(x[cols], y[rows])
    plon, plat = from_grid(src, xx, yy)
    lat_c, lon_c = output_grid(bounds_wesn, dx_deg)
    fp, n_fp = _footprint(src, arrays, t, t0_ep, footprint_hours, rows, cols)
    slots: List[Dict[str, np.ndarray]] = []
    for _w, i in picks:
        dbz, observed = _frame_dbz(src, arrays, i, rows, cols, fp, noise_dbz)
        slots.append(superob(dbz, observed, plat, plon, lat_c, lon_c, noise_dbz=noise_dbz, min_coverage=min_coverage))
    area_cov = float(np.mean([np.isfinite(s["dbz"]).mean() for s in slots]))
    if area_cov < float(min_area_coverage):
        raise MissingDataError(
            f"THE {src.key.upper()} COMPOSITE OBSERVES {100.0 * area_cov:.1f}% OF THE AREA at {t0:%Y-%m-%dT%H:%MZ} "
            f"(< {100.0 * min_area_coverage:.0f}%, --min-area-coverage): no radar of {src.label} sees most of it")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"composite_dbz_{src.key}_{t0:%Y%m%dT%H%MZ}.npz"
    n_echo = int(sum(int((np.nan_to_num(s["dbz"], nan=-99.0) >= noise_dbz).sum()) for s in slots))
    n_clear = int(sum(int(s["no_echo"].sum()) for s in slots))
    np.savez_compressed(
        out, schema=np.array(SCHEMA), source=np.array(src.key), label=np.array(src.label),
        product=np.array(src.product), operator=np.array(src.operator),
        operator_top_m_agl=np.float64(src.top_m_agl), extra_sigma_dbz=np.float64(src.extra_sigma_dbz),
        no_echo_basis=np.array(src.no_echo_basis + (f" ({n_fp} hourly frames)" if fp is not None else "")),
        store=np.array(f"bkr/precipradar/{src.store}.icechunk"), snapshot=np.array(snapshot),
        slot_epoch=np.array([w for w, _ in picks], np.float64),
        frame_epoch=np.array([float(t[i]) for _, i in picks], np.float64),
        cadence_s=np.float64(cad), lat_centers=lat_c, lon_centers=lon_c, dx_deg=np.float64(dx_deg),
        dbz=np.stack([s["dbz"] for s in slots]), no_echo=np.stack([s["no_echo"] for s in slots]),
        coverage=np.stack([s["coverage"] for s in slots]), noise_dbz=np.float64(noise_dbz),
        min_coverage=np.float64(min_coverage), area_coverage=np.float64(area_cov),
        t0_epoch=np.float64(t0_ep))
    print(f"[composite {src.key}] {len(picks)} frames, {lat_c.size}x{lon_c.size} cells of {dx_deg:g} deg, "
          f"{100.0 * area_cov:.0f}% of the area observed, {n_echo} cell-slots above {noise_dbz:g} dBZ and {n_clear} "
          f"no-echo cell-slots -> {out}")
    return out


def build_composite(t0: dt.datetime, bounds_wesn: Tuple[float, float, float, float], window_min: int, out_dir: Path,
                    *, source: str = "auto", root: Optional[str] = None,
                    opener: Optional[Callable[[Source], Tuple[Any, str]]] = None, **kw: Any) -> Path:
    """The file of ``source`` or, with ``auto``, of the first of :data:`AUTO_ORDER` that observes the area in the
    window.  ``opener(src)`` returns a store's (arrays, snapshot id) (tests)."""
    if source not in SOURCE_KEYS:
        raise RefusedInputError(f"UNKNOWN COMPOSITE {source!r}: expected one of {', '.join(SOURCE_KEYS)}")
    order = list(AUTO_ORDER) if source == "auto" else [source]
    failed = []
    for key in order:
        src = SOURCES[key]
        if src.refusal is not None:
            raise MissingDataError(src.refusal)
        if source == "auto" and grid_fraction(src, bounds_wesn) == 0.0:
            failed.append(f"{key}: the area is outside its grid")
            continue
        try:
            arrays, snap = opener(src) if opener is not None else _open(src, root)
            return build_source(src, t0, bounds_wesn, window_min, out_dir, arrays=arrays, snapshot=snap, **kw)
        except MissingDataError as exc:
            if source != "auto":
                raise
            failed.append(f"{key}: {exc}")
    raise MissingDataError("NO RADAR COMPOSITE covers the area at "
                           f"{t0:%Y-%m-%dT%H:%MZ} (bkr/precipradar holds European composites only): " + "; ".join(failed))


def coverage_rows(bounds_wesn: Tuple[float, float, float, float]) -> List[Dict[str, Any]]:
    """Per composite: how much of the area its grid holds, its archive span and product (``woof rda coverage``)."""
    rows = []
    for key in AUTO_ORDER:
        src = SOURCES[key]
        frac = grid_fraction(src, bounds_wesn)
        status = ("outside its grid" if frac == 0.0 else "the grid holds the area" if frac == 1.0
                  else f"the grid holds {100.0 * frac:.0f}% of the area")
        rows.append({"source": key, "label": src.label, "status": status, "grid_fraction": round(frac, 3),
                     "archive": src.span, "operator": src.operator, "product": src.product,
                     "builder": f"woof rda build-composite --source {key}"})
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .. import area as rda_area
    from .mtg import _utc

    ap = argparse.ArgumentParser(prog="woof rda build-composite", description=__doc__.split("\n\n")[0])
    ap.add_argument("--t0", required=True, help="analysis time (UTC ISO)")
    ap.add_argument("--bounds", default=None, help="W,E,S,N")
    ap.add_argument("--area", default=None, help="the run's --area instead of --bounds (woof_rda.area)")
    ap.add_argument("--source", default="auto", choices=SOURCE_KEYS,
                    help="the composite (default auto: OPERA, then the Nordic, then the UK composite)")
    ap.add_argument("--window-min", type=int, default=15, help="frames from t0 - window to t0 (default 15)")
    ap.add_argument("--dx-deg", type=float, default=DX_DEG, help="output grid spacing in latitude (default 0.02)")
    ap.add_argument("--noise-dbz", type=float, default=NOISE_DBZ, help="below this a pixel is no echo (default 5)")
    ap.add_argument("--min-coverage", type=float, default=MIN_COVERAGE,
                    help="observed fraction a cell needs (default 0.5)")
    ap.add_argument("--min-area-coverage", type=float, default=MIN_AREA_COVERAGE,
                    help="observed fraction of the area below which the composite is refused (default 0.05)")
    ap.add_argument("--footprint-hours", type=int, default=FOOTPRINT_HOURS,
                    help="OPERA: hours of hourly frames whose values mark the radar footprint (default 24)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", default=None, help="bkr/precipradar root (default: $WOOF_PRECIPRADAR_ROOT or the bucket)")
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    if not args.dx_deg > 0.0 or not 0.0 < args.min_coverage <= 1.0 or not 0.0 <= args.min_area_coverage <= 1.0:
        raise RefusedInputError("INVALID --dx-deg / --min-coverage / --min-area-coverage: expected dx > 0 and "
                                "fractions in (0, 1]")
    bounds = rda_area.builder_bounds(args.bounds, args.area, wraps=True)
    build_composite(_utc(args.t0), bounds, args.window_min, args.out_dir, source=args.source, root=args.root,
                    dx_deg=args.dx_deg, noise_dbz=args.noise_dbz, min_coverage=args.min_coverage,
                    min_area_coverage=args.min_area_coverage, footprint_hours=args.footprint_hours)
    return 0


if __name__ == "__main__":
    sys.exit(main())
