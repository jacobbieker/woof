"""WIS2 observations as Earth2Studio data-assimilation frames (opt-in).

:mod:`woof.obs.wis2` reads and quality-controls the WIS2 Global Cache archive
(``bkr/obs/wis2.icechunk``). This module lays the same reports out the way
Earth2Studio's observation sources do, so an Earth2Studio DA model takes them
in place of, or beside, its own archive:

* ``prepbufr``: the wide conventional frame of ``NNJAObsConv(layout="wide",
  original_event=True)``. One row per report level with PrepBUFR's report
  type (``type``), level category (``level_cat``) and message class
  (``class``), u, v, q, t and station pressure as ``observation_<v>`` and
  ``quality_<v>``. HealDA v2's ``prepbufr`` stream.
* ``gpsro``: the wide frame of ``NNJAObsConv`` for GPS-RO: the
  ionosphere-corrected bending angle (``observation_gps``, rad) at each
  tangent point with ``elev`` the impact height, the profile's flags as
  ``quality_gps``, and the refractivity levels (``observation_gps_refractivity``)
  at the occultation point. HealDA v2's ``gpsro`` stream.
* ``satwnd``: the wide frame of ``NNJAObsSatwnd``: AMV u and v at the assigned
  pressure with the satellite, the computation method and the NCEP dump
  subset (``NC005xxx``) that the HealDA loader types it from. HealDA v2's
  ``satwnd`` stream. WIS2 carries no GOES or Himawari AMVs; ``amv_direct``
  (opt-in, :mod:`woof.obs.e2s_amv_direct`) adds them from NOAA's open archives.
* ``surface``: a long frame (``time``, ``lat``, ``lon``, ``variable``,
  ``observation``) of screen-level and sea-level observations under
  Earth2Studio's variable names (``t2m``, ``d2m``, ``u10m``, ``v10m``,
  ``msl``, ``sp``), the layout ``ISDHourly`` and ``GHCNHourly`` return and the
  surface DA models (StormCast SDA, CorrDiff SDA, ``InterpEquirectangular``)
  read.

Quality control is :mod:`woof.obs.wis2`'s, unchanged: the store's flags, the
gross bounds, the TEMP part checks, corrections and duplicates. Every value
that passes gets PrepBUFR quality mark 2 (neither checked nor flagged), as
most NNJA values carry; the model's own checks then apply. Each row also
carries the WRFDA OBSPROC error of its value (``error_<v>``, from
:mod:`woof.obs.obserr_wrfda`, the same numbers the neutral table and obs_gts
carry); no Earth2Studio model reads them today.

Report types (PrepBUFR table 2 conventions, as NNJA writes them):

========================  =========  ======  =====  ==============================
WIS2 family               mass/wind  class   CAT    pressure (``pres``)
========================  =========  ======  =====  ==============================
SYNOP with ps             181 / 281  ADPSFC  0 / 6  station pressure
SYNOP with MSL only       183 / 284  ADPSFC  0 / 6  MSL reduced to the station (ISA)
ship and buoy             180 / 280  SFCSHP  0 / 6  station (else MSL) pressure
TEMP                      120 / 220  ADPUPA  0,1,2  the level's
AMDAR                     131 / 231  AIRCFT  6      ISA pressure of the flight level
wind profiler             229        PROFLR  4      ISA pressure of the height
ASCAT (Metop)             290        ASCATW  6      1013 hPa, 10 m (station_elev)
========================  =========  ======  =====  ==============================

Other scatterometers are dropped (HealDA treats ASCAT as the only one), as
are profiler levels without a height and AMVs whose satellite has no NCEP
subset here (counted). ``cycle_time`` is the six-hourly cycle whose
[-3 h, +3 h) window holds the report (the NNJA file it would sit in).

The frames are written as Parquet with a JSON receipt (store snapshot,
window, QC counts, rows per stream and type) by :func:`build` and
``woof obs wis2 e2s``; ``woof fetch --source earth2-healda-v2
--earth2-obs wis2`` builds and passes them to the model
(:mod:`woof.obs.e2s_obs_merge`).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from woof.obs import wis2, wis2_e2s_sat

GLOBE = (-90.0, 90.0, -180.0, 180.0)
WINDOW_HOURS = (-45, 3)  # HealDA v2's observation window around the analysis time
QUALITY_MARK = 2.0
CONVENTIONAL_STREAMS = ("prepbufr", "gpsro", "satwnd", "surface")
RADIANCE_STREAMS = tuple(wis2_e2s_sat.SENSORS)  # woof.obs.wis2_e2s_sat
STREAMS = CONVENTIONAL_STREAMS + RADIANCE_STREAMS
HEALDA_STREAMS = ("prepbufr", "gpsro", "satwnd") + wis2_e2s_sat.FED
CONVENTIONAL_FAMILIES = ("land", "ocean", "sonde", "aircraft", "profiler", "scat")
SCHEMA = "woof.obs.wis2-e2s/v2"  # v2: radiance streams; bump when a reader change alters the frames

METOP_SAIDS = (3, 4, 5)  # Metop-B, -A, -C: ASCAT
ASCAT_PRESSURE_PA = 101300.0
ASCAT_HEIGHT_M = 10.0
MANDATORY_PA = np.array([100000, 92500, 85000, 70000, 50000, 40000, 30000, 25000, 20000, 15000, 10000,
                         7000, 5000, 3000, 2000, 1000, 700, 500, 300, 200, 100], float)
SURFACE_MATCH_M = 0.1  # wis2 sets a sonde's surface level to the station elevation
# PrepBUFR types: (mass, wind, class) per surface family; "msl" when only MSL is reported.
SURFACE_TYPES = {"land": (181, 281, "ADPSFC"), "land_msl": (183, 284, "ADPSFC"), "ocean": (180, 280, "SFCSHP")}
# ISA reduction of MSL pressure to a station height (the standard atmosphere's troposphere).
ISA_LAPSE, ISA_T0, ISA_EXPONENT = 0.0065, 288.15, 5.2559
_BOLTON_A, _BOLTON_B, _BOLTON_C, _EPSILON = 611.2, 17.67, 243.5, 0.622  # woof.obs.column_operators

PREPBUFR_VALUES = ("u", "v", "q", "t", "pres")
PREPBUFR_COLUMNS = ("time", "report_time", "pres", "elev", "type", "level_cat", "class", "lat", "lon",
                    "report_lat", "report_lon", "station", "station_elev", "pressure_quality", "cycle_time",
                    *(f"observation_{v}" for v in PREPBUFR_VALUES), *(f"quality_{v}" for v in PREPBUFR_VALUES),
                    "error_u", "error_v", "error_t", "error_td", "error_pres")

# NCEP SATWND dump subsets by satellite and SWCM (the NNJA archive's, 2026-01-15T00):
# the HealDA loader types each wind from (subset, satellite, SWCM).
GOES_SAIDS = tuple(range(257, 280))
HIMAWARI_SAIDS = (171, 172, 173, 174)
METEOSAT_SAIDS = tuple(range(50, 72))
INSAT_SAIDS = (470, 471, 473, 474)
AMV_SUBSETS = (
    (GOES_SAIDS, {1: "NC005030", 2: "NC005032", 3: "NC005034", 4: "NC005031", 5: "NC005031"}),
    (HIMAWARI_SAIDS, {1: "NC005044", 2: "NC005045", 3: "NC005046", 4: "NC005046", 5: "NC005046"}),
    (METEOSAT_SAIDS, {1: "NC005067", 2: "NC005068", 3: "NC005069", 4: "NC005069", 5: "NC005069"}),
    (INSAT_SAIDS, {1: "NC005024", 2: "NC005025", 3: "NC005026", 4: "NC005026", 5: "NC005026"}),
    ((854,), {1: "NC005072"}),
)
AMV_POLAR_SUBSETS = {"AVHRR": {1: "NC005081"}, "VIIRS": {1: "NC005091"},
                     "MODIS": {1: "NC005070", 3: "NC005071", 4: "NC005071", 5: "NC005071"}}
AMV_SUB_WINDOW = np.timedelta64(6, "h")  # the AMV group is read six hours at a time


class E2SError(wis2.Wis2Error):
    """The frames cannot be built for the request."""


# ----------------------------------------------------------------------------- helpers
def cycle_of(when) -> np.ndarray:
    """The six-hourly cycle whose [-3 h, +3 h) window holds ``when`` (datetime64)."""
    seconds = np.asarray(when, "datetime64[s]").astype(np.int64)
    six = 6 * 3600
    return (np.floor((seconds + 3 * 3600) / six).astype(np.int64) * six).astype("datetime64[s]")


def specific_humidity(td_k, p_pa):
    """kg/kg from dewpoint and pressure (Bolton, as woof.obs.column_operators)."""
    td_c = np.asarray(td_k, float) - 273.15
    p = np.asarray(p_pa, float)
    with np.errstate(invalid="ignore", over="ignore"):
        e = _BOLTON_A * np.exp(_BOLTON_B * td_c / (td_c + _BOLTON_C))
        return _EPSILON * e / (p - (1.0 - _EPSILON) * e)


def station_pressure_from_msl(slp_pa, elev_m):
    """MSL pressure reduced to a station height through the ISA troposphere."""
    return np.asarray(slp_pa, float) * (1.0 - ISA_LAPSE * np.asarray(elev_m, float) / ISA_T0) ** ISA_EXPONENT


def _lon360(lon):
    return np.mod(np.asarray(lon, float), 360.0)


class _Errors:
    """WRFDA OBSPROC errors per (FM, hPa), cached: the table is a scalar lookup."""

    def __init__(self, table):
        self.table, self.cache = table, {}

    def __call__(self, fm, p_pa, z_m):
        p_pa, z_m = np.asarray(p_pa, float), np.asarray(z_m, float)
        out = {k: np.full(p_pa.shape, np.nan) for k in ("u", "v", "t", "td", "p")}
        if self.table is None:
            return out
        for n in range(p_pa.size):
            p, z = p_pa.flat[n], z_m.flat[n]
            key = (fm, round(p / 100.0) if np.isfinite(p) else None, None if np.isfinite(p) else
                   (round(z) if np.isfinite(z) else None))
            if key[1] is None and key[2] is None:
                continue
            if key not in self.cache:
                try:
                    self.cache[key] = self.table.errors(fm, key[1] * 100.0 if key[1] is not None else None,
                                                        float(key[2]) if key[2] is not None else None)
                except (NotImplementedError, ValueError):
                    self.cache[key] = {}
            for k in out:
                out[k].flat[n] = self.cache[key].get(k, np.nan)
        return out


class _Rows:
    """Column blocks appended per family, concatenated once."""

    def __init__(self, columns):
        self.columns, self.blocks = columns, []

    def add(self, n, **values):
        if n:
            self.blocks.append((n, values))

    def frame(self):
        import pandas as pd
        out = {}
        for name in self.columns:
            parts = []
            for n, values in self.blocks:
                value = values.get(name)
                if value is None:
                    value = np.full(n, np.nan)
                elif np.ndim(value) == 0:
                    value = np.full(n, value, dtype=object if isinstance(value, str) else None)
                parts.append(np.asarray(value))
            out[name] = np.concatenate(parts) if parts else np.zeros(0)
        return pd.DataFrame(out)


def _marks(values):
    return np.where(np.isfinite(values), QUALITY_MARK, np.nan)


def _times_ns(values):
    import pandas as pd
    return pd.to_datetime(np.asarray(values, "datetime64[s]")).astype("datetime64[ns]")


# ----------------------------------------------------------------------------- prepbufr
def prepbufr_frame(reports, counts: Counter, errors=None):
    """The wide conventional frame of ``reports`` (:mod:`woof.obs.wis2`, gross-bounded)."""
    import pandas as pd
    err = _Errors(errors)
    rows = _Rows(PREPBUFR_COLUMNS)
    for rep in reports:
        if rep.family in ("land", "ocean"):
            _surface_rows(rep, rows, err, counts)
        elif rep.family == "sonde":
            _sonde_rows(rep, rows, err, counts)
        elif rep.family == "aircraft":
            _single_level_rows(rep, rows, err, counts, mass=131, wind=231, klass="AIRCFT", cat=6)
        elif rep.family == "profiler":
            _profiler_rows(rep, rows, err, counts)
        elif rep.family == "scat":
            _scat_rows(rep, rows, err, counts)
        else:
            counts[f"e2s_prepbufr_family_{rep.family}_not_conventional"] += 1
    frame = rows.frame()
    if frame.empty:
        return _typed_prepbufr(frame)
    frame = frame.sort_values(["cycle_time", "type", "station", "report_time"], kind="stable")
    return _typed_prepbufr(frame.reset_index(drop=True))


def _typed_prepbufr(frame):
    """NNJA's dtypes: float32 values, uint16 codes, categorical strings, ns times."""
    import pandas as pd
    out = pd.DataFrame(index=frame.index)
    for name in PREPBUFR_COLUMNS:
        values = frame[name] if name in frame else pd.Series(np.zeros(0))
        if name in ("time", "report_time", "cycle_time"):
            out[name] = pd.to_datetime(values.to_numpy()).astype("datetime64[ns]") if len(values) \
                else pd.Series(np.zeros(0, "datetime64[ns]"))
        elif name in ("type", "level_cat", "pressure_quality"):
            out[name] = values.astype(np.float64).fillna(0).astype(np.uint16)
        elif name in ("class", "station"):
            out[name] = values.astype(str).astype("category")
        elif name.startswith("quality_"):
            out[name] = values.astype(np.float64)
        else:
            out[name] = values.astype(np.float32)
    return out


def _wind(rep):
    return wis2.wind_components(rep.spd, rep.wdir)


def _surface_rows(rep, rows, err, counts):
    elev = float(rep.elev) if rep.family == "land" else 0.0
    ps = float(rep.p[0])
    if not np.isfinite(ps) and rep.family == "ocean":
        ps = float(rep.slp)
    if np.isfinite(ps):
        kind = rep.family
        pres, obs_pres = ps, ps
    elif np.isfinite(rep.slp) and np.isfinite(elev):
        kind = "land_msl"
        pres, obs_pres = float(station_pressure_from_msl(rep.slp, elev)), np.nan
    else:
        counts[f"e2s_{rep.family}_no_pressure"] += 1
        return
    mass, wind, klass = SURFACE_TYPES[kind]
    t, td = float(rep.t[0]), float(rep.td[0])
    q = float(specific_humidity(td, pres))
    u, v = (float(x[0]) for x in _wind(rep))
    e = err(rep.fm, [pres], [elev])
    t_ns = _times_ns([rep.time])
    common = dict(time=t_ns, report_time=t_ns, cycle_time=_times_ns(cycle_of([rep.time])), pres=[pres],
                  lat=[rep.lat], lon=[_lon360(rep.lon)], report_lat=[rep.lat], report_lon=[_lon360(rep.lon)],
                  station=rep.station, station_elev=[elev], pressure_quality=QUALITY_MARK, **{"class": klass})
    if np.isfinite(t) or np.isfinite(q) or np.isfinite(obs_pres):
        rows.add(1, **common, elev=[elev], type=mass, level_cat=0.0, observation_t=[t], observation_q=[q],
                 observation_pres=[obs_pres], quality_t=_marks([t]), quality_q=_marks([q]),
                 quality_pres=_marks([obs_pres]), error_t=e["t"], error_td=e["td"],
                 error_pres=np.where(np.isfinite(obs_pres), e["p"], np.nan))
        counts[f"e2s_type_{mass}"] += 1
    if np.isfinite(u) and np.isfinite(v):
        rows.add(1, **common, elev=[np.nan], type=wind, level_cat=6.0, observation_u=[u], observation_v=[v],
                 quality_u=_marks([u]), quality_v=_marks([v]), error_u=e["u"], error_v=e["v"])
        counts[f"e2s_type_{wind}"] += 1


def _sonde_rows(rep, rows, err, counts):
    p = rep.p
    placed = np.isfinite(p)
    counts["e2s_sonde_level_without_pressure"] += int((~placed).sum())
    if not placed.any():
        return
    idx = np.nonzero(placed)[0]
    p, z, t, td = p[idx], rep.z[idx], rep.t[idx], rep.td[idx]
    u, v = (x[idx] for x in _wind(rep))
    q = specific_humidity(td, p)
    surface = np.isfinite(z) & (np.abs(z - rep.elev) < SURFACE_MATCH_M)
    mandatory = np.isin(np.round(p), MANDATORY_PA)
    cat = np.where(surface, 0.0, np.where(mandatory, 1.0, 2.0))
    obs_pres = np.where(surface, p, np.nan)
    e = err(rep.fm, p, z)
    when = _times_ns(rep.level_time[idx])
    n = idx.size
    common = dict(time=when, report_time=_times_ns(np.full(n, rep.time)),
                  cycle_time=_times_ns(cycle_of(np.full(n, rep.time))), pres=p,
                  lat=rep.level_lat[idx], lon=_lon360(rep.level_lon[idx]), report_lat=np.full(n, rep.lat),
                  report_lon=np.full(n, _lon360(rep.lon)), station=rep.station,
                  station_elev=np.full(n, rep.elev), pressure_quality=QUALITY_MARK, level_cat=cat,
                  **{"class": "ADPUPA"})
    m = np.isfinite(t) | np.isfinite(q) | np.isfinite(obs_pres)
    if m.any():
        rows.add(int(m.sum()), **{k: (v_[m] if np.ndim(v_) else v_) for k, v_ in common.items()},
                 elev=z[m], type=120, observation_t=t[m], observation_q=q[m], observation_pres=obs_pres[m],
                 quality_t=_marks(t[m]), quality_q=_marks(q[m]), quality_pres=_marks(obs_pres[m]),
                 error_t=e["t"][m], error_td=e["td"][m], error_pres=np.where(surface, e["p"], np.nan)[m])
        counts["e2s_type_120"] += int(m.sum())
    w = np.isfinite(u) & np.isfinite(v)
    if w.any():
        # NNJA leaves a pressure-placed sonde wind's height empty; the loader fills it from pressure.
        rows.add(int(w.sum()), **{k: (v_[w] if np.ndim(v_) else v_) for k, v_ in common.items()},
                 elev=np.full(int(w.sum()), np.nan), type=220, observation_u=u[w], observation_v=v[w],
                 quality_u=_marks(u[w]), quality_v=_marks(v[w]), error_u=e["u"][w], error_v=e["v"][w])
        counts["e2s_type_220"] += int(w.sum())


def _single_level_rows(rep, rows, err, counts, *, mass, wind, klass, cat):
    p, z = float(rep.p[0]), float(rep.z[0])
    if not np.isfinite(p):
        counts[f"e2s_{rep.family}_no_pressure"] += 1
        return
    t, q = float(rep.t[0]), float(specific_humidity(rep.td[0], p))
    u, v = (float(x[0]) for x in _wind(rep))
    e = err(rep.fm, [p], [z])
    t_ns = _times_ns([rep.time])
    common = dict(time=t_ns, report_time=t_ns, cycle_time=_times_ns(cycle_of([rep.time])), pres=[p], elev=[z],
                  lat=[rep.lat], lon=[_lon360(rep.lon)], report_lat=[rep.lat], report_lon=[_lon360(rep.lon)],
                  station=rep.station, station_elev=[z], pressure_quality=QUALITY_MARK, level_cat=float(cat),
                  **{"class": klass})
    if np.isfinite(t) or np.isfinite(q):
        rows.add(1, **common, type=mass, observation_t=[t], observation_q=[q], quality_t=_marks([t]),
                 quality_q=_marks([q]), error_t=e["t"], error_td=e["td"])
        counts[f"e2s_type_{mass}"] += 1
    if np.isfinite(u) and np.isfinite(v):
        rows.add(1, **common, type=wind, observation_u=[u], observation_v=[v], quality_u=_marks([u]),
                 quality_v=_marks([v]), error_u=e["u"], error_v=e["v"])
        counts[f"e2s_type_{wind}"] += 1


def _profiler_rows(rep, rows, err, counts):
    z = rep.z
    u, v = _wind(rep)
    good = np.isfinite(z) & np.isfinite(u) & np.isfinite(v)
    if not good.any():
        return
    z, u, v = z[good], u[good], v[good]
    p = wis2.isa_pressure(z)
    e = err(rep.fm, p, z)
    n = int(good.sum())
    rows.add(n, time=_times_ns(np.full(n, rep.time)), report_time=_times_ns(np.full(n, rep.time)),
             cycle_time=_times_ns(cycle_of(np.full(n, rep.time))), pres=p, elev=z, lat=np.full(n, rep.lat),
             lon=np.full(n, _lon360(rep.lon)), report_lat=np.full(n, rep.lat), report_lon=np.full(n, _lon360(rep.lon)),
             station=rep.station, station_elev=np.full(n, rep.elev), pressure_quality=QUALITY_MARK, level_cat=4.0,
             type=229, observation_u=u, observation_v=v, quality_u=_marks(u), quality_v=_marks(v),
             error_u=e["u"], error_v=e["v"], **{"class": "PROFLR"})
    counts["e2s_type_229"] += n


def _scat_rows(rep, rows, err, counts):
    try:
        said = int(rep.station.split("-", 1)[1])
    except (IndexError, ValueError):
        said = -1
    if said not in METOP_SAIDS:
        counts[f"e2s_scat_satellite_{said}_not_ascat"] += 1
        return
    u, v = (float(x[0]) for x in _wind(rep))
    if not (np.isfinite(u) and np.isfinite(v)):
        return
    e = err(rep.fm, [ASCAT_PRESSURE_PA], [ASCAT_HEIGHT_M])
    t_ns = _times_ns([rep.time])
    rows.add(1, time=t_ns, report_time=t_ns, cycle_time=_times_ns(cycle_of([rep.time])), pres=[ASCAT_PRESSURE_PA],
             elev=[np.nan], lat=[rep.lat], lon=[_lon360(rep.lon)], report_lat=[rep.lat],
             report_lon=[_lon360(rep.lon)], station=rep.station, station_elev=[ASCAT_HEIGHT_M],
             pressure_quality=QUALITY_MARK, level_cat=6.0, type=290, observation_u=[u], observation_v=[v],
             quality_u=_marks([u]), quality_v=_marks([v]), error_u=e["u"], error_v=e["v"], **{"class": "ASCATW"})
    counts["e2s_type_290"] += 1


# ----------------------------------------------------------------------------- GNSS-RO bending angles
GPSRO_COLUMNS = ("time", "elev", "type", "class", "lat", "lon", "station", "radius_curvature",
                 "geoid_undulation", "cycle_time", "observation_gps", "quality_gps",
                 "observation_gps_refractivity", "quality_gps_refractivity")


def gpsro_frame(root, start, end, counts: Counter, box=GLOBE):
    """Bending angles (and any refractivity levels) of every occultation in the window.

    Template 310026 lists, per bending-angle level, the tangent point and one
    entry per frequency (mean frequency, impact parameter, bending angle and its
    error); the entry at mean frequency 0 is the ionosphere-corrected angle the
    frame carries. A profile is refused as :func:`woof.obs.wis2.ro_reports`
    refuses one (store flags, template, the non-nominal flag bits, under 100 %
    confidence), and each copy of an occultation is kept once, the first to
    arrive. A level is dropped with 0 % confidence. The profile flags (0-33-039)
    travel as ``quality_gps`` for the model's own checks.
    """
    import pandas as pd
    group = wis2._group(root, "satellite/gnss_ro")
    index, time = wis2._sat_select(group, start, end, box, counts, "e2s_ro")
    counts["e2s_ro_in_window"] += len(index)
    if index.size == 0:
        return _typed_gpsro(pd.DataFrame({k: [] for k in GPSRO_COLUMNS}))
    ok = wis2._quality_ok(group, "quality_flag", index, counts, "e2s_ro") \
        & wis2._templates_ok(group, index, wis2.RO_TEMPLATES, counts, "e2s_ro")
    flags = wis2._column(group["radio_occultation_data_quality_flags"], index) \
        if "radio_occultation_data_quality_flags" in group else np.zeros(len(index))
    bits = np.where(np.isfinite(flags), flags, 0).astype(np.int64)
    for bit, meaning in wis2.RO_FLAG_BITS.items():
        hit = (bits & (1 << (16 - bit))) != 0
        counts[f"e2s_ro_flag_{meaning}"] += int((hit & ok).sum())
        ok &= ~hit
    index, time, bits = index[ok], time[ok], bits[ok]
    if index.size == 0:
        return _typed_gpsro(pd.DataFrame({k: [] for k in GPSRO_COLUMNS}))

    def table(name):
        if name not in group:
            return np.full((len(index), 1), np.nan)
        return np.atleast_2d(wis2._numbers(group[name], index).reshape(len(index), -1))

    sat = wis2._column(group["satellite_identifier"], index)
    ptid = wis2._column(group["platform_transmitter_id_number"], index)
    radius = wis2._column(group["earth_local_radius_of_curvature"], index)
    geoid = wis2._column(group["geoid_undulation"], index) if "geoid_undulation" in group \
        else np.zeros(len(index))
    reps = table("extended_delayed_descriptor_replication_factor")
    nfreq = table("delayed_descriptor_replication_factor")
    impact, freq, bend = table("impact_parameter"), table("mean_frequency"), table("bending_angle")
    conf, lat, lon = table("percent_confidence"), table("latitude"), table("longitude")
    height, refr = table("height"), table("atmospheric_refractivity")
    received = wis2._received(group, index)
    rows = _Rows(GPSRO_COLUMNS)
    seen = set()
    for n in np.argsort(received.astype(np.int64), kind="stable"):  # the first arrival of a copy wins
        sid = int(sat[n]) if np.isfinite(sat[n]) else -1
        tx = int(ptid[n]) if np.isfinite(ptid[n]) else -1
        key = (sid, tx, time[n])
        if key in seen:
            counts["e2s_ro_duplicate_copy"] += 1
            continue
        if not (np.isfinite(conf[n, 0]) and conf[n, 0] >= wis2.RO_PCCF_MIN):
            counts["e2s_ro_profile_confidence_below_100"] += 1
            continue
        if not np.isfinite(radius[n]):
            counts["e2s_ro_no_radius_of_curvature"] += 1
            continue
        seen.add(key)  # a refused copy does not claim the key: a later valid copy is kept
        n_bend = int(reps[n, 0]) if np.isfinite(reps[n, 0]) else 0
        n_ref = int(reps[n, 1]) if reps.shape[1] > 1 and np.isfinite(reps[n, 1]) else 0
        station = f"{sid:04d}{tx:04d}"
        cycle = cycle_of([time[n]])[0]
        common = dict(type=float(sid), station=station, radius_curvature=float(radius[n]),
                      geoid_undulation=float(geoid[n]) if np.isfinite(geoid[n]) else 0.0,
                      cycle_time=_times_ns([cycle])[0], **{"class": "GPSRO"})
        # The ionosphere-corrected entry of each bending-angle level.
        per_level = nfreq[n, :n_bend]
        if n_bend and np.isfinite(per_level).all() and per_level.sum() <= impact.shape[1]:
            starts = np.concatenate([[0], np.cumsum(per_level.astype(np.int64))[:-1]])
            sizes = per_level.astype(np.int64)
        else:
            per = impact.shape[1] // max(n_bend, 1) if n_bend else 0
            starts, sizes = np.arange(n_bend) * per, np.full(n_bend, per)
        level = np.full(n_bend, -1)
        for k in range(n_bend):
            entries = starts[k] + np.arange(sizes[k])
            entries = entries[entries < freq.shape[1]]
            zero = entries[freq[n, entries] == 0.0]
            if zero.size:
                level[k] = zero[0]
        have = level >= 0
        j = level[have]
        value = np.where(2 * j < bend.shape[1], bend[n, np.minimum(2 * j, bend.shape[1] - 1)], np.nan)
        ip = impact[n, j]
        lev_conf = conf[n, 1:1 + n_bend][have] if conf.shape[1] > n_bend else np.full(j.size, np.nan)
        tlat = lat[n, 1:1 + n_bend][have] if lat.shape[1] > n_bend else np.full(j.size, np.nan)
        tlon = lon[n, 1:1 + n_bend][have] if lon.shape[1] > n_bend else np.full(j.size, np.nan)
        good = np.isfinite(value) & (value > 0) & np.isfinite(ip) & np.isfinite(tlat) & np.isfinite(tlon)
        zero_conf = good & (lev_conf == 0)
        counts["e2s_ro_level_confidence_zero"] += int(zero_conf.sum())
        good &= ~zero_conf
        m = int(good.sum())
        if m:
            rows.add(m, time=_times_ns(np.full(m, time[n])), elev=ip[good] - radius[n], lat=tlat[good],
                     lon=_lon360(tlon[good]), observation_gps=value[good], quality_gps=np.full(m, float(bits[n])),
                     **common)
            counts["e2s_ro_bending_levels"] += m
        else:
            counts["e2s_ro_no_bending_angle"] += 1
        if n_ref and m:
            h = height[n, :n_ref]
            nv = refr[n, 0:2 * n_ref:2] if refr.shape[1] >= 2 * n_ref else np.full(n_ref, np.nan)
            ok_ref = np.isfinite(h) & np.isfinite(nv) & (nv > 0)
            r = int(ok_ref.sum())
            if r:
                rows.add(r, time=_times_ns(np.full(r, time[n])), elev=h[ok_ref], lat=np.full(r, lat[n, 0]),
                         lon=np.full(r, _lon360(lon[n, 0])), observation_gps_refractivity=nv[ok_ref],
                         quality_gps_refractivity=np.full(r, float(bits[n])), **common)
                counts["e2s_ro_refractivity_levels"] += r
        if m:
            counts["e2s_ro_profiles"] += 1
    frame = rows.frame()
    if not frame.empty:
        frame = frame.sort_values(["cycle_time", "time", "station"], kind="stable").reset_index(drop=True)
    return _typed_gpsro(frame)


def _typed_gpsro(frame):
    import pandas as pd
    out = pd.DataFrame(index=frame.index)
    for name in GPSRO_COLUMNS:
        values = frame[name] if name in frame else pd.Series(np.zeros(0))
        if name in ("time", "cycle_time"):
            out[name] = pd.to_datetime(values.to_numpy()).astype("datetime64[ns]") if len(values) \
                else pd.Series(np.zeros(0, "datetime64[ns]"))
        elif name == "type":
            out[name] = values.astype(np.float64).fillna(0).astype(np.uint16)
        elif name in ("class", "station"):
            out[name] = values.astype(str).astype("category")
        elif name in ("lat", "lon", "elev"):
            out[name] = values.astype(np.float32)
        else:
            out[name] = values.astype(np.float64)
    return out


# ----------------------------------------------------------------------------- AMVs
SATWND_COLUMNS = ("time", "pres", "class", "lat", "lon", "quality", "cycle_time", "satellite_id", "subset",
                  "wind_method", "wind_method_local", "height_method", "satellite_za", "observation_u",
                  "observation_v", "error_u", "error_v")


def amv_subset(said: int, method: int, imager: str | None) -> str | None:
    """The NCEP SATWND dump subset of an AMV, or None where none is mapped."""
    if imager:
        return AMV_POLAR_SUBSETS.get(imager, {}).get(method)
    for saids, by_method in AMV_SUBSETS:
        if said in saids:
            return by_method.get(method)
    return None


def amv_arrays(root, start, end, box, counts: Counter) -> dict:
    """The AMVs :func:`woof.obs.wis2.amv_reports` keeps, as arrays (vectorized, six hours at a time).

    The same checks in the same order: store flags, the WMO AMV template, a
    quality index without forecast of at least 80, an assigned pressure of
    100-1000 hPa, the wind, a known platform, and one copy of each wind (the
    first to arrive). Adds the computation method, height method and zenith
    angle the dump subsets need.
    """
    lo, hi = wis2._window(start, end)
    parts = []
    begin = lo
    while begin <= hi:
        finish = min(hi, begin + AMV_SUB_WINDOW - np.timedelta64(1, "s"))
        parts.append(_amv_window(root, begin, finish, box, counts))
        begin = finish + np.timedelta64(1, "s")
    keys = parts[0].keys() if parts else ()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def _amv_window(root, start, end, box, counts):
    group = wis2._group(root, "satellite/amv")
    index, time = wis2._sat_select(group, start.astype(object), end.astype(object), box, counts, "e2s_amv")
    counts["e2s_amv_in_window"] += len(index)
    empty = {k: np.zeros(0) for k in ("time", "lat", "lon", "p", "u", "v", "said", "method", "height_method",
                                       "zenith", "qi", "imager")}
    empty["time"] = np.zeros(0, "datetime64[s]")
    empty["imager"] = np.zeros(0, object)
    if index.size == 0:
        return empty
    ok = wis2._quality_ok(group, "quality_flag", index, counts, "e2s_amv") \
        & wis2._templates_ok(group, index, wis2.AMV_TEMPLATES, counts, "e2s_amv")
    index, time = index[ok], time[ok]
    if index.size == 0:
        return empty
    col = lambda name: wis2._column(group[name], index) if name in group else np.full(len(index), np.nan)  # noqa: E731
    sat, instrument = col("satellite_identifier"), col("satellite_instruments")
    p = wis2._quality_column(group, "pressure", index, col("pressure"), counts, "e2s_amv")
    spd = wis2._value(group, "wind_speed", index, counts, "e2s_amv")
    wdir = wis2._value(group, "wind_direction", index, counts, "e2s_amv")
    apps = np.atleast_2d(wis2._numbers(group["standard_generating_application"], index).reshape(len(index), -1))
    conf = np.atleast_2d(wis2._numbers(group["percent_confidence"], index).reshape(len(index), -1))
    width = min(apps.shape[1], conf.shape[1])
    typed = np.where(apps[:, :width] == wis2.QI_WITHOUT_FORECAST, conf[:, :width], np.nan)
    first = np.argmax(np.isfinite(typed), axis=1)
    qi = typed[np.arange(len(index)), first]
    lat, lon = col("latitude"), col("longitude")
    received = wis2._received(group, index)
    good_w = wis2._wind_ok(spd, wdir, counts, "e2s_amv")
    method, hmethod, zenith = col("satellite_derived_wind_computation_method"), \
        col("height_assignment_method"), col("satellite_zenith_angle")
    no_qi = ~np.isfinite(qi)
    low_qi = ~no_qi & (qi < wis2.AMV_QI_MIN)
    bad_p = ~no_qi & ~low_qi & ~(np.isfinite(p) & (p >= wis2.AMV_PRESSURE_BOUNDS[0])
                                 & (p <= wis2.AMV_PRESSURE_BOUNDS[1]))
    counts["e2s_amv_qi_missing"] += int(no_qi.sum())
    counts["e2s_amv_qi_below_minimum"] += int(low_qi.sum())
    counts["e2s_amv_pressure_out_of_bounds"] += int(bad_p.sum())
    keep = ~no_qi & ~low_qi & ~bad_p & good_w
    inst = np.where(np.isfinite(instrument), instrument, -1).astype(np.int64)
    imager = np.array([wis2.POLAR_INSTRUMENTS.get(int(i)) for i in inst], dtype=object)
    said = np.where(np.isfinite(sat), sat, -1).astype(np.int64)
    known = (imager != None) | np.isin(said, wis2.GEO_SATELLITES)  # noqa: E711
    for s in np.unique(said[keep & ~known]):
        counts[f"e2s_amv_platform_{int(s)}_unknown"] += int((said[keep & ~known] == s).sum())
    keep &= known
    rows = np.nonzero(keep)[0]
    rows = rows[np.argsort(received[rows].astype(np.int64), kind="stable")]
    key = np.rec.fromarrays([said[rows], time[rows].astype(np.int64), np.round(lat[rows], 2),
                             np.round(lon[rows], 2), np.round(p[rows] / 10.0)])
    _, first_copy = np.unique(key, return_index=True)
    counts["e2s_amv_duplicate_copy"] += rows.size - first_copy.size
    rows = np.sort(rows[first_copy])
    u, v = wis2.wind_components(spd[rows], wdir[rows])
    return {"time": time[rows], "lat": lat[rows], "lon": lon[rows], "p": p[rows], "u": u, "v": v,
            "said": said[rows].astype(float), "method": method[rows], "height_method": hmethod[rows],
            "zenith": zenith[rows], "qi": qi[rows], "imager": imager[rows]}


def satwnd_frame(amv: dict, counts: Counter, errors=None):
    """The wide ``NNJAObsSatwnd`` frame of :func:`amv_arrays`'s winds.

    An ``amv["subset"]`` entry (the direct archives', :mod:`woof.obs.e2s_amv_direct`)
    names a wind's subset; None there, or no entry, maps it by satellite and method.
    """
    import pandas as pd
    n = amv["time"].size
    method = np.where(np.isfinite(amv["method"]), amv["method"], -1).astype(np.int64)
    given = amv.get("subset")  # the direct archives' winds know theirs (woof.obs.e2s_amv_direct)
    subset = np.array([given[k] if given is not None and given[k] is not None else amv_subset(int(s), int(m), i)
                       for k, (s, m, i) in enumerate(zip(amv["said"], method, amv["imager"]))], dtype=object)
    mapped = np.array([s is not None for s in subset], bool) if n else np.zeros(0, bool)
    for s, m in sorted(set(zip(amv["said"][~mapped].astype(int).tolist(), method[~mapped].tolist()))):
        counts[f"e2s_amv_satellite_{s}_method_{m}_no_subset"] += int(
            ((amv["said"][~mapped] == s) & (method[~mapped] == m)).sum())
    keep = np.nonzero(mapped)[0]
    err = _Errors(errors)
    e = err(88, amv["p"][keep], np.full(keep.size, np.nan)) if keep.size else {"u": np.zeros(0), "v": np.zeros(0)}
    when = amv["time"][keep]
    frame = pd.DataFrame({
        "time": _times_ns(when), "pres": amv["p"][keep].astype(np.float32),
        "class": pd.Categorical(np.full(keep.size, "SATWND")),
        "lat": amv["lat"][keep].astype(np.float32), "lon": _lon360(amv["lon"][keep]).astype(np.float32),
        "quality": np.full(keep.size, np.nan), "cycle_time": _times_ns(cycle_of(when)),
        "satellite_id": amv["said"][keep].astype(np.uint16), "subset": pd.Categorical(subset[keep].astype(str)),
        "wind_method": method[keep].astype(np.uint8), "wind_method_local": np.full(keep.size, np.nan),
        "height_method": amv["height_method"][keep].astype(np.float64),
        "satellite_za": amv["zenith"][keep].astype(np.float64),
        "observation_u": amv["u"][keep].astype(np.float32), "observation_v": amv["v"][keep].astype(np.float32),
        "error_u": e["u"].astype(np.float32), "error_v": e["v"].astype(np.float32)})
    for name in np.unique(subset[keep].astype(str)) if keep.size else ():
        counts[f"e2s_satwnd_{name}"] += int((subset[keep] == name).sum())
    if not frame.empty:
        frame = frame.sort_values(["cycle_time", "time"], kind="stable").reset_index(drop=True)
    return frame


# ----------------------------------------------------------------------------- surface long frame
SURFACE_COLUMNS = ("time", "lat", "lon", "variable", "observation", "station", "elev", "class", "error")


def surface_frame(reports, counts: Counter, errors=None):
    """Screen-level and sea-level observations in Earth2Studio's long layout (``lon`` 0-360).

    Variables: ``t2m`` and ``d2m`` (K), ``u10m`` and ``v10m`` (m/s), ``msl`` and
    ``sp`` (Pa), from SYNOP, ship and buoy reports, and ASCAT's 10 m wind.
    """
    import pandas as pd
    err = _Errors(errors)
    cols = {k: [] for k in SURFACE_COLUMNS}

    def add(rep, variable, value, error):
        if np.isfinite(value):
            cols["time"].append(rep.time)
            cols["lat"].append(rep.lat)
            cols["lon"].append(float(_lon360(rep.lon)))
            cols["variable"].append(variable)
            cols["observation"].append(float(value))
            cols["station"].append(rep.station)
            cols["elev"].append(float(rep.elev))
            cols["class"].append(rep.family)
            cols["error"].append(float(error))

    for rep in reports:
        if rep.family == "scat":
            try:
                said = int(rep.station.split("-", 1)[1])
            except (IndexError, ValueError):
                said = -1
            if said not in METOP_SAIDS:
                continue
        elif rep.family not in ("land", "ocean"):
            continue
        p = float(rep.p[0]) if np.isfinite(rep.p[0]) else (float(rep.slp) if np.isfinite(rep.slp) else 101325.0)
        e = err(rep.fm if rep.family != "scat" else 281, [p], [rep.elev])
        u, v = (float(x[0]) for x in _wind(rep))
        add(rep, "t2m", rep.t[0], e["t"][0])
        add(rep, "d2m", rep.td[0], e["td"][0])
        add(rep, "u10m", u, e["u"][0])
        add(rep, "v10m", v, e["v"][0])
        add(rep, "sp", rep.p[0], e["p"][0])
        add(rep, "msl", rep.slp, wis2.SLP_ERROR_PA)
    frame = pd.DataFrame(cols)
    frame["time"] = _times_ns(np.asarray(cols["time"], "datetime64[s]"))
    for name in ("lat", "lon", "observation", "elev", "error"):
        frame[name] = frame[name].astype(np.float32)
    for name, n in frame["variable"].value_counts().items():
        counts[f"e2s_surface_{name}"] += int(n)
    return frame.sort_values(["time", "station"], kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------------- build and write
def build(init, out_dir, *, streams=HEALDA_STREAMS, window_hours=WINDOW_HOURS, root=None, snapshot=None,
          box=GLOBE, amv_direct=(), amv_get=None, amv_store=None) -> dict:
    """Read the window around ``init``, build ``streams`` and write each as ``<stream>.parquet``.

    Returns the receipt, also written as ``wis2-e2s.json``: the store and
    snapshot, the window, rows per stream and per report type, and every QC
    count. ``amv_direct`` (opt-in; :data:`woof.obs.e2s_amv_direct.KNOWN_SOURCES`)
    adds the AMVs WIS2 lacks to ``satwnd`` from the producers' open archives
    (``amv_get`` and ``amv_store`` replace the HTTP reader and the GOES point
    store opener, for tests).
    """
    from woof.obs import e2s_amv_direct
    from woof.obs.obserr_wrfda import ObsErrTable
    unknown = sorted(set(streams) - set(STREAMS))
    if unknown:
        raise E2SError(f"unknown stream(s) {unknown}; known: {', '.join(STREAMS)}")
    amv_direct = tuple(dict.fromkeys(amv_direct or ()))
    unknown = sorted(set(amv_direct) - set(e2s_amv_direct.KNOWN_SOURCES))
    if unknown:
        raise E2SError(f"unknown AMV source(s) {unknown}; known: {', '.join(e2s_amv_direct.KNOWN_SOURCES)}")
    init = np.datetime64(wis2._naive(init), "s")
    start = (init + np.timedelta64(int(window_hours[0]), "h")).astype(object)
    end = (init + np.timedelta64(int(window_hours[1]), "h")).astype(object)
    snapshot_id = snapshot
    if root is None:
        root, snapshot_id = wis2.open_store(snapshot=snapshot)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = ObsErrTable.load()
    counts = Counter()
    frames = {}
    if "prepbufr" in streams or "surface" in streams:
        families = [f for f in CONVENTIONAL_FAMILIES if "prepbufr" in streams or f in ("land", "ocean", "scat")]
        reports = []
        for family in families:
            reader = wis2.READERS[family]
            try:
                part = reader(root, start, end, box, counts, extras=True) if family == "land" \
                    else reader(root, start, end, box, counts)
            except wis2.Wis2Error as error:
                if "has no group" not in str(error):
                    raise
                counts[f"e2s_{family}_group_missing"] += 1
                continue
            part = [rep for rep in part if wis2._gross_bounds(rep, counts)]
            counts[f"{family}_reports"] += len(part)
            reports.extend(part)
        if "prepbufr" in streams:
            frames["prepbufr"] = prepbufr_frame(reports, counts, errors)
        if "surface" in streams:
            frames["surface"] = surface_frame(reports, counts, errors)
    if "gpsro" in streams:
        frames["gpsro"] = gpsro_frame(root, start, end, counts, box)
    if "satwnd" in streams:
        amv = amv_arrays(root, start, end, box, counts)
        if amv_direct:
            direct = e2s_amv_direct.amv_arrays(start, end, box, counts, amv_direct,
                                               **({"get": amv_get} if amv_get is not None else {}),
                                               **({"open_store": amv_store} if amv_store is not None else {}))
            amv = e2s_amv_direct.merge(amv, direct, counts)
        frames["satwnd"] = satwnd_frame(amv, counts, errors)
    channels = {}
    for name in streams:
        if name not in RADIANCE_STREAMS:
            continue
        try:
            frames[name], channels[name] = wis2_e2s_sat.build_sensor(root, name, start, end, counts, box)
        except wis2.Wis2Error as error:
            if "has no group" not in str(error) and "no segment in the window" not in str(error):
                raise
            counts[f"e2s_{name}_missing"] += 1
    files = {}
    for name, frame in frames.items():
        path = out_dir / f"{name}.parquet"
        if name in RADIANCE_STREAMS:  # a pyarrow table: the channel lists stay fixed-size
            import pyarrow.parquet as pq
            pq.write_table(frame, path)
            files[name] = {"path": path.name, "rows": int(frame.num_rows)}
        else:
            frame.to_parquet(path, index=False)
            files[name] = {"path": path.name, "rows": int(len(frame))}
    receipt = {"schema": SCHEMA, "store": f"s3://{wis2.BUCKET}/{wis2.PREFIX}", "snapshot": snapshot_id,
               "init": str(init), "window_hours": [int(h) for h in window_hours], "box": list(box),
               "start": str(np.datetime64(start, "s")), "end": str(np.datetime64(end, "s")),
               "requested": list(streams), "streams": files, "channels": channels, "quality_mark": QUALITY_MARK,
               "errors": "WRF 4.7.1 OBSPROC obserr.txt (woof/obs/data/wrfda_obserr.txt)",
               "licence": "WMO Unified Data Policy (Resolution 1, Cg-Ext(2021)) core data via the WIS2 Global Cache",
               "amv_direct": {"sources": list(amv_direct) if "satwnd" in streams else [],
                              "licences": {s: e2s_amv_direct.LICENCES[s] for s in amv_direct}},
               "qc": dict(sorted(counts.items()))}
    (out_dir / "wis2-e2s.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _cli(args) -> int:
    streams = tuple(s.strip() for s in args.streams.split(",") if s.strip())
    try:
        receipt = build(dt.datetime.fromisoformat(args.init.replace("Z", "+00:00")), args.out, streams=streams,
                        window_hours=tuple(args.window), snapshot=args.snapshot,
                        amv_direct=tuple(s.strip() for s in (args.amv_direct or "").split(",") if s.strip()))
    except wis2.Wis2Error as error:
        print(f"woof obs wis2 e2s: {error}", file=sys.stderr)
        return 1
    print(json.dumps({k: receipt[k] for k in ("snapshot", "init", "start", "end", "streams")}, indent=2))
    return 0


def register_cli(sub) -> None:
    """``woof obs wis2 e2s``: write the Earth2Studio DA frames of one analysis time."""
    p = sub.add_parser("e2s", help="write WIS2 observations as Earth2Studio DA frames (HealDA v2 prepbufr, "
                                   "gpsro, satwnd, amsua, iasi, cris; a long surface frame for the surface DA "
                                   "models; radiance sensors for fine-tuning)")
    p.add_argument("--init", required=True, help="analysis time, ISO 8601 UTC")
    p.add_argument("--out", required=True, help="directory for <stream>.parquet and wis2-e2s.json")
    p.add_argument("--streams", default=",".join(HEALDA_STREAMS),
                   help=f"comma list of {', '.join(STREAMS)} (default: HealDA v2's: "
                        f"{', '.join(HEALDA_STREAMS)}; {', '.join(wis2_e2s_sat.FINE_TUNING)} are for fine-tuning "
                        "and no unmodified model reads them)")
    p.add_argument("--window", nargs=2, type=int, default=list(WINDOW_HOURS), metavar=("FROM_H", "TO_H"),
                   help="window around --init in hours (default HealDA v2's -45 3)")
    p.add_argument("--snapshot", help="read this Icechunk snapshot id instead of main's head")
    p.add_argument("--amv-direct", default="", metavar="SOURCES",
                   help="opt-in: add the AMVs WIS2 lacks to satwnd from the producers' open archives, a comma "
                        "list of goes (GOES-R ABI DMW, read in place from bkr/geo's point stores; goes-nodd reads "
                        "NOAA's NODD files instead) and himawari (AHI NESDIS NDMW, NOAA NODD); "
                        "a satellite's product-hour WIS2 already holds is kept from WIS2 (woof.obs.e2s_amv_direct)")
    p.set_defaults(func=_cli)


__all__ = ["CONVENTIONAL_STREAMS", "HEALDA_STREAMS", "RADIANCE_STREAMS", "STREAMS", "amv_arrays", "amv_subset", "build", "cycle_of", "gpsro_frame",
           "prepbufr_frame", "register_cli", "satwnd_frame", "specific_humidity", "surface_frame"]
