"""Snow and ice verification harness: readers and scores (opt-in; never run by a forecast).

Observation readers
-------------------
* :func:`read_wis2_snow` -- SYNOP ``snow_depth`` (m) and ``present_weather`` (BUFR 020003) from
  Source Cooperative ``bkr/obs/wis2.icechunk``, group ``land/reports`` (anonymous, read-only).  ``woof.obs.wis2`` drops
  both fields; this reads them straight from the store.  :func:`present_weather_class` maps a code
  to a precipitation-type class.
* :func:`read_mrms_ptype` -- the MRMS ``precipitation_flag`` (CONUS, 0.01 deg) from
  ``bkr/mrms/mrms.icechunk``, mapped to the same classes by :func:`mrms_flag_class`.
* :func:`read_snotel` -- NRCS SNOTEL SWE and snow depth, from the AWDB REST service.
* :func:`read_snodas` -- NOHRSC SNODAS SWE and depth (NSIDC G02158), reusing the decoder of
  :mod:`woof.ingest.snow_analysis`.
* :func:`read_osisaf_sic` -- OSI SAF OSI-401 daily sea-ice concentration on its 10 km polar grid.

Sources outside ``bkr/`` are read from the public provider and cached under
``$WOOF_SNOWICE_CACHE`` (default ``~/.cache/woof/snowice``).  Nothing is written to any store.

Scores (pure numpy)
-------------------
* :func:`continuous_scores` -- n, bias (forecast - observation), RMSE, MAE for depth and SWE.
* :func:`contingency` / :func:`categorical_scores` -- a class table plus, per class, hit rate,
  false-alarm ratio, frequency bias, CSI, ETS and HSS (one class against the rest), and the
  multi-category HSS.
* :func:`iiee` -- integrated ice-edge error (over plus under, in km2) and the extent error.

Forecast side: :func:`read_field` reads a WRF, MPAS or plain lat/lon NetCDF variable and
:func:`nearest_sample` samples it at points.  Nothing here changes a forecast.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tarfile
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from woof.obs import wis2_qc
import warnings

BUCKET = "us-west-2.opendata.source.coop"
#: The maintained WIS2 archive and its BUFR land reports.  (``bkr/obs/wis2_land.icechunk``, the
#: earlier per-family store, holds no snow depth after 2026-11-09.)
WIS2 = "bkr/obs/wis2.icechunk"
WIS2_LAND_GROUP = "land/reports"
MRMS = "bkr/mrms/mrms.icechunk"
AWDB = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"
OSISAF = "https://thredds.met.no/thredds/fileServer/osisaf/met.no/ice/conc/{t:%Y}/{t:%m}/ice_conc_{hem}_polstere-100_multi_{t:%Y%m%d}1200.nc"
IN_TO_M = 0.0254
OSISAF_CELL_KM2 = 100.0  # nominal 10 km cell; true area varies with the projection scale factor, see osisaf_cell_area_km2

#: Precipitation-type classes shared by the SYNOP and MRMS decoders and forecast fields.
CLASSES = ("none", "rain", "snow", "mixed")
NONE, RAIN, SNOW, MIXED = range(4)
UNKNOWN = -1


class SnowIceError(RuntimeError):
    """A source cannot be read for the request."""


def cache_dir(name: str) -> Path:
    base = os.environ.get("WOOF_SNOWICE_CACHE") or str(Path.home() / ".cache" / "woof" / "snowice")
    path = Path(base) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _utc(value) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _np_time(value) -> np.datetime64:
    return np.datetime64(_utc(value).replace(tzinfo=None), "s")


# --------------------------------------------------------------------------- present weather
def present_weather_class(code: float) -> int:
    """BUFR 020003 present weather -> :data:`CLASSES` index, or ``UNKNOWN`` (excluded from scoring).

    Codes 0-99 are WMO code table 4677 (ww) and 100-199 are 100 + table 4680 (automatic stations);
    anything at or above 200 is a missing indicator.  Only precipitation falling at the report time
    is a class: ww 20-29 (precipitation in the past hour, not now) and the types that do not name a
    phase (unspecified precipitation, thunderstorms, hail) are ``UNKNOWN``; rain, mixed and snow showers take their phase; fog, mist and
    drifting snow are ``none``.
    """
    if not np.isfinite(code) or code < 0 or code >= 200 or code != int(code):
        return UNKNOWN
    c = int(code)
    if c >= 100:
        c -= 100
        if c in (0, 4, 5, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20) or 30 <= c <= 36:
            return NONE
        if c in (22, 23, 43, 44) or 50 <= c <= 53 or 57 <= c <= 63 or c in (81, 82):
            return RAIN
        if c in (24, 45, 46, 77, 78, 85, 86) or 70 <= c <= 73:
            return SNOW
        if c in (25, 47, 48, 83, 84) or 54 <= c <= 56 or 64 <= c <= 68 or 74 <= c <= 76:
            return MIXED
        return UNKNOWN
    if c <= 19 or 30 <= c <= 49:
        return NONE
    if c in (50, 51, 52, 53, 54, 55, 58, 59, 60, 61, 62, 63, 64, 65, 80, 81, 82, 91, 92):
        return RAIN
    if c in (56, 57, 66, 67, 68, 69, 79, 83, 84):
        return MIXED
    if 70 <= c <= 78 or c in (85, 86):
        return SNOW
    return UNKNOWN


def mrms_flag_class(flag) -> np.ndarray:
    """MRMS PrecipFlag -> :data:`CLASSES` (int8 array).  0 none; 1 warm stratiform, 4 convective,
    7 tropical/stratiform, 10 cool stratiform, 91 and 96 tropical mixes and 6 hail are rain; 3 is snow;
    -3 (no coverage) and anything else is ``UNKNOWN``."""
    flag = np.asarray(flag)
    out = np.full(flag.shape, UNKNOWN, np.int8)
    out[flag == 0] = NONE
    out[np.isin(flag, (1, 2, 4, 5, 6, 7, 10, 91, 96))] = RAIN
    out[flag == 3] = SNOW
    return out


# --------------------------------------------------------------------------- store readers
def _icechunk_store(prefix: str, snapshot: str | None = None):
    try:
        import icechunk
    except ImportError:
        raise SnowIceError("the bkr store readers need icechunk and zarr (`pip install icechunk zarr`)") from None
    storage = icechunk.s3_storage(bucket=BUCKET, prefix=prefix, region="us-west-2", anonymous=True)
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session(snapshot_id=snapshot) if snapshot else repo.readonly_session("main")
    return session.store


def _wis2_land(snapshot=None):
    """The land-report group of the WIS2 archive as an xarray dataset (lazy)."""
    import xarray as xr
    return xr.open_zarr(_icechunk_store(WIS2, snapshot), group=WIS2_LAND_GROUP, consolidated=False)


def _columns_at(ds, names, rows) -> dict:
    """``rows`` (sorted indices) of the named columns, read chunk by chunk: the store is not in time
    order, so one window's rows can lie far apart among millions of others."""
    step = (ds[names[0]].encoding.get("preferred_chunks") or {}).get(ds[names[0]].dims[0]) or 524288
    out = {n: [] for n in names}
    for chunk in np.unique(rows // step):
        here = rows[rows // step == chunk]
        lo, hi = int(here[0]), int(here[-1]) + 1
        for n in names:
            out[n].append(ds[n][lo:hi].values[here - lo])
    return {n: np.concatenate(v) for n, v in out.items()}


def wis2_snow_span(*, snapshot=None):
    """``(first, last)`` time (datetime64[s]) with a snow depth in the store, or None.  Stations that
    report a time still to come are not counted."""
    ds = _wis2_land(snapshot)
    times = ds["time"].values.astype("datetime64[s]")
    times = times[np.isfinite(ds["snow_depth"].values)]
    times = times[times <= np.datetime64(datetime.now(timezone.utc).replace(tzinfo=None), "s")]
    return (times.min(), times.max()) if times.size else None


def read_wis2_snow(start, end, bbox=None, *, snapshot=None) -> dict:
    """SYNOP snow depth and present weather in ``[start, end]`` from ``bkr/obs/wis2.icechunk``
    (``land/reports``).

    ``bbox`` is ``(south, north, west, east)``.  Returns equal-length arrays: ``station_id``, ``lat``,
    ``lon``, ``elev``, ``time`` (datetime64[s]), ``snow_depth`` (m, NaN when unreported), ``weather``
    (the raw 020003 code, NaN when unreported) and ``ptype`` (class index, ``UNKNOWN`` if absent).  A
    corrected report (higher ``update_sequence_number``) replaces the original for the station and time.
    The store's quality flags are applied to the depth only with :mod:`woof.obs.wis2_qc` on.  A window with no report at all is warned about, naming
    the store and its last date.
    """
    ds = _wis2_land(snapshot)
    times = ds["time"].values.astype("datetime64[s]")
    t0, t1 = _np_time(start), _np_time(end)
    hits = np.nonzero((times >= t0) & (times <= t1))[0]
    if hits.size == 0:
        span = wis2_snow_span(snapshot=snapshot)
        warnings.warn(f"{WIS2} ({WIS2_LAND_GROUP}) holds no report in {t0}..{t1}; its last snow depth "
                      f"is at {span[1] if span else 'no time at all'}", stacklevel=2)
        return _empty_wis2()
    names = ("station_id", "latitude", "longitude", "station_elevation", "time", "snow_depth",
             "present_weather", "update_sequence_number")
    t = _columns_at(ds, names + wis2_qc.quality_names(("snow_depth",)), hits)
    wis2_qc.apply(t, ("snow_depth",), "land")
    keep = np.ones(hits.size, bool)
    lat = np.asarray(t["latitude"], np.float64)
    lon = np.asarray(t["longitude"], np.float64)
    keep &= np.isfinite(lat) & np.isfinite(lon)
    if bbox is not None:
        s, n, w, e = bbox
        keep &= (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
    depth = np.asarray(t["snow_depth"], np.float64)
    weather = np.asarray(t["present_weather"], np.float64)
    keep &= np.isfinite(depth) | np.isfinite(weather)
    idx = np.nonzero(keep)[0]
    sid = np.array([str(x) for x in t["station_id"][idx]])
    when = t["time"][idx].astype("datetime64[s]")
    seq = np.asarray(t["update_sequence_number"], np.float64)[idx]
    best: dict = {}
    for j in range(idx.size):
        key = (sid[j], when[j])
        if key not in best or seq[j] >= seq[best[key]]:
            best[key] = j
    sel = np.array(sorted(best.values()), dtype=np.int64)
    i = idx[sel]
    ptype = np.array([present_weather_class(c) for c in weather[i]], np.int8)
    d = depth[i].copy()
    d[(d < 0) | (d > 20.0)] = np.nan  # BUFR "trace"/special values and gross errors are not depths
    return {"station_id": sid[sel], "lat": lat[i], "lon": lon[i],
            "elev": np.asarray(t["station_elevation"], np.float64)[i],
            "time": when[sel], "snow_depth": d, "weather": weather[i], "ptype": ptype}


def _empty_wis2() -> dict:
    return {"station_id": np.array([], str), "lat": np.array([]), "lon": np.array([]), "elev": np.array([]),
            "time": np.array([], "datetime64[s]"), "snow_depth": np.array([]), "weather": np.array([]),
            "ptype": np.array([], np.int8)}


def mrms_times(*, snapshot=None) -> np.ndarray:
    """The MRMS store's time axis (datetime64[s]; the store is not sorted and is sparse)."""
    import zarr
    group = zarr.open_group(_icechunk_store(MRMS, snapshot), mode="r")
    return group["time"][:].astype("datetime64[s]")


def read_mrms_ptype(when, *, tolerance_s=180, snapshot=None):
    """``(lat (ny,), lon (nx,), class grid (ny, nx) int8, valid time)`` for the MRMS scan nearest ``when``.

    ``lon`` is in -180..180.  Raises :class:`SnowIceError` when no scan is within ``tolerance_s``."""
    import zarr
    group = zarr.open_group(_icechunk_store(MRMS, snapshot), mode="r")
    times = group["time"][:].astype("datetime64[s]")
    target = _np_time(when)
    k = int(np.argmin(np.abs((times - target).astype("timedelta64[s]").astype(np.int64))))
    gap = abs(int((times[k] - target).astype("timedelta64[s]").astype(np.int64)))
    if gap > tolerance_s:
        raise SnowIceError(f"the MRMS store has no scan within {tolerance_s} s of {target} (nearest {times[k]})")
    flag = group["precipitation_flag"][k]
    lat = np.asarray(group["latitude"][:], np.float64)
    lon = np.asarray(group["longitude"][:], np.float64)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    return lat, lon, mrms_flag_class(flag), times[k]


def mrms_at_points(grid, lat, lon, plat, plon) -> np.ndarray:
    """Class at each point from an :func:`read_mrms_ptype` grid (nearest pixel; latitudes may be descending)."""
    plat = np.asarray(plat, np.float64)
    plon = np.asarray(plon, np.float64)
    dlat = abs(lat[1] - lat[0])
    dlon = abs(lon[1] - lon[0])
    inside = (plat >= lat.min() - dlat / 2) & (plat <= lat.max() + dlat / 2) \
        & (plon >= lon.min() - dlon / 2) & (plon <= lon.max() + dlon / 2)
    j = np.rint((plat - lat[0]) / (lat[1] - lat[0])).astype(np.int64)
    i = np.rint((plon - lon[0]) / (lon[1] - lon[0])).astype(np.int64)
    j = np.clip(j, 0, lat.size - 1)
    i = np.clip(i, 0, lon.size - 1)
    out = grid[j, i].astype(np.int8)
    out[~inside] = UNKNOWN
    return out


# --------------------------------------------------------------------------- SNOTEL
def _get(url: str, timeout=120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "woof-snowice-verif"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def snotel_stations() -> list[dict]:
    """Active SNOTEL stations (network ``SNTL``), cached: triplet, lat, lon, elevation_m, tz_hours."""
    path = cache_dir("snotel") / "stations-sntl.json"
    if not path.is_file():
        raw = _get(f"{AWDB}/stations?networkCds=SNTL&activeOnly=true")
        path.write_bytes(raw)
    rows = [r for r in json.loads(path.read_text()) if r.get("networkCode") == "SNTL"]  # the service ignores networkCds
    return [{"triplet": r["stationTriplet"], "lat": float(r["latitude"]), "lon": float(r["longitude"]),
             "elev": float(r["elevation"]) * 0.3048, "tz": float(r.get("dataTimeZone", 0.0))} for r in rows]


def read_snotel(valid, bbox=None, *, batch=100) -> dict:
    """SNOTEL SWE and snow depth (m) at the hour nearest ``valid`` (UTC), from the AWDB hourly series.

    Hourly stamps are station local standard time (``dataTimeZone``); each station's value is the one
    closest to ``valid`` within 90 minutes.  Returns arrays ``station_id``, ``lat``, ``lon``, ``elev``,
    ``swe`` and ``depth`` (m; NaN when missing).  Cached per day under ``$WOOF_SNOWICE_CACHE/snotel``."""
    valid = _utc(valid)
    stations = snotel_stations()
    if bbox is not None:
        s, n, w, e = bbox
        stations = [r for r in stations if s <= r["lat"] <= n and w <= r["lon"] <= e]
    day = valid.date()
    begin, end = day - timedelta(days=1), day + timedelta(days=1)
    swe, depth = {}, {}
    for k in range(0, len(stations), batch):
        group = stations[k:k + batch]
        query = urllib.parse.urlencode({
            "stationTriplets": ",".join(r["triplet"] for r in group), "elements": "WTEQ,SNWD",
            "duration": "HOURLY", "beginDate": begin.isoformat(), "endDate": end.isoformat()})
        cache = cache_dir("snotel") / f"hourly-{day}-{_digest(query)}.json"
        if not cache.is_file():
            cache.write_bytes(_get(f"{AWDB}/data?{query}"))
        tz = {r["triplet"]: r["tz"] for r in group}
        for rec in json.loads(cache.read_text()):
            trip = rec["stationTriplet"]
            for block in rec.get("data", ()):
                code = block["stationElement"]["elementCode"]
                best, gap = None, 90 * 60 + 1
                for item in block.get("values", ()):
                    if item.get("value") is None:
                        continue
                    local = datetime.strptime(item["date"], "%Y-%m-%d %H:%M")
                    utc = (local - timedelta(hours=tz[trip])).replace(tzinfo=timezone.utc)
                    g = abs((utc - valid).total_seconds())
                    if g < gap:
                        best, gap = float(item["value"]) * IN_TO_M, g
                if best is not None:
                    (swe if code == "WTEQ" else depth)[trip] = best
    rows = [r for r in stations if r["triplet"] in swe or r["triplet"] in depth]
    return {"station_id": np.array([r["triplet"] for r in rows]),
            "lat": np.array([r["lat"] for r in rows]), "lon": np.array([r["lon"] for r in rows]),
            "elev": np.array([r["elev"] for r in rows]),
            "swe": np.array([swe.get(r["triplet"], np.nan) for r in rows]),
            "depth": np.array([depth.get(r["triplet"], np.nan) for r in rows])}


def _digest(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- SNODAS
def read_snodas(date, *, archive: Path | None = None):
    """``(swe_m, depth_m, header)`` for the SNODAS 06Z analysis of ``date`` (NSIDC G02158, masked CONUS).

    Fetched from NSIDC into ``$WOOF_SNOWICE_CACHE/snodas`` unless ``archive`` names a tar already on disk."""
    from woof.ingest.snow_analysis import read_nohrsc_member
    date = _utc(date)
    if archive is None:
        archive = cache_dir("snodas") / f"SNODAS_{date:%Y%m%d}.tar"
        if not archive.is_file():
            url = (f"https://noaadata.apps.nsidc.org/NOAA/G02158/masked/{date:%Y}/{date:%m}_{date:%b}/"
                   f"SNODAS_{date:%Y%m%d}.tar")
            part = archive.with_name(archive.name + f".part{os.getpid()}")
            part.write_bytes(_get(url, timeout=300))
            if not tarfile.is_tarfile(part):
                part.unlink()
                raise SnowIceError(f"{url} is not a tar archive")
            os.replace(part, archive)
    stem = "us_ssmv1{code}tS__T0001TTNATS%s05HP001" % date.strftime("%Y%m%d")
    with tarfile.open(archive) as tar:
        swe, head = read_nohrsc_member(tar, stem.format(code="1034"))
        depth, _ = read_nohrsc_member(tar, stem.format(code="1036"))
    return swe, depth, head


def snodas_at_points(values, head, plat, plon) -> np.ndarray:
    """Nearest SNODAS pixel at each point (NaN outside the grid or on a no-data pixel)."""
    x0, y0 = float(head["Benchmark x-axis coordinate"]), float(head["Benchmark y-axis coordinate"])
    rx, ry = float(head["X-axis resolution"]), float(head["Y-axis resolution"])
    ny, nx = values.shape
    lon = ((np.asarray(plon, np.float64) + 180.0) % 360.0) - 180.0
    col = np.rint((lon - x0) / rx).astype(np.int64)
    row = np.rint((y0 - np.asarray(plat, np.float64)) / ry).astype(np.int64)
    inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
    out = values[np.clip(row, 0, ny - 1), np.clip(col, 0, nx - 1)].copy()
    out[~inside] = np.nan
    return out


# --------------------------------------------------------------------------- OSI SAF
def read_osisaf_sic(date, hemisphere="nh"):
    """``(lat, lon, sic fraction 0..1 with NaN where invalid, grid file path)`` for OSI SAF OSI-401 at 12 UTC."""
    import netCDF4
    date = _utc(date)
    if hemisphere not in ("nh", "sh"):
        raise ValueError("hemisphere is nh or sh")
    path = cache_dir("osisaf") / f"ice_conc_{hemisphere}_{date:%Y%m%d}1200.nc"
    if not path.is_file():
        url = OSISAF.format(t=date, hem=hemisphere)
        part = path.with_name(path.name + f".part{os.getpid()}")
        part.write_bytes(_get(url, timeout=300))
        os.replace(part, path)
    with netCDF4.Dataset(path) as d:
        conc = np.ma.filled(d["ice_conc"][0].astype(np.float64), np.nan) / 100.0
        lat = np.asarray(d["lat"][:], np.float64)
        lon = np.asarray(d["lon"][:], np.float64)
    conc[(conc < 0) | (conc > 1.0)] = np.nan
    return lat, lon, conc, path


# --------------------------------------------------------------------------- forecast side
def read_field(path, var, *, index=0):
    """``(lat, lon, values)`` flattened, from a WRF history (``XLAT``/``XLONG``), an MPAS history
    (``latCell``/``lonCell`` in radians) or a lat/lon NetCDF (1-D or 2-D ``lat``/``lon``).  ``index`` is
    the time index of a variable with a leading time axis."""
    import netCDF4
    with netCDF4.Dataset(path) as d:
        v = d.variables
        if var not in v:
            raise SnowIceError(f"{path} has no variable {var!r}")
        data = np.ma.filled(v[var][:].astype(np.float64), np.nan)
        if "XLAT" in v:
            lat = np.asarray(v["XLAT"][0] if v["XLAT"].ndim == 3 else v["XLAT"][:], np.float64)
            lon = np.asarray(v["XLONG"][0] if v["XLONG"].ndim == 3 else v["XLONG"][:], np.float64)
        elif "latCell" in v:
            lat = np.degrees(np.asarray(v["latCell"][:], np.float64))
            lon = np.degrees(np.asarray(v["lonCell"][:], np.float64))
        else:
            la = "lat" if "lat" in v else "latitude"
            lo = "lon" if "lon" in v else "longitude"
            lat, lon = np.asarray(v[la][:], np.float64), np.asarray(v[lo][:], np.float64)
            if lat.ndim == 1 and lon.ndim == 1:
                lon, lat = np.meshgrid(lon, lat)
    if data.ndim == lat.ndim + 1:
        data = data[index]
    if data.shape != lat.shape:
        raise SnowIceError(f"{var} has shape {data.shape} but the grid is {lat.shape}")
    lon = ((lon + 180.0) % 360.0) - 180.0
    return lat.reshape(-1), lon.reshape(-1), data.reshape(-1)


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def nearest_sample(lat, lon, values, plat, plon, *, max_km=50.0) -> np.ndarray:
    """Value of the nearest field point at each ``(plat, plon)``; NaN beyond ``max_km``."""
    from scipy.spatial import cKDTree
    ok = np.isfinite(lat) & np.isfinite(lon)
    tree = cKDTree(_xyz(lat[ok], lon[ok]))
    dist, k = tree.query(_xyz(np.asarray(plat, np.float64), np.asarray(plon, np.float64)))
    out = np.asarray(values, np.float64)[ok][k]
    out[dist * 6371.0 > max_km] = np.nan
    return out


# --------------------------------------------------------------------------- scores
def continuous_scores(obs, fc) -> dict:
    """n, bias (forecast - observation), RMSE, MAE and the observed and forecast means over finite pairs."""
    obs, fc = np.asarray(obs, np.float64), np.asarray(fc, np.float64)
    ok = np.isfinite(obs) & np.isfinite(fc)
    n = int(ok.sum())
    if not n:
        return {"n": 0}
    e = fc[ok] - obs[ok]
    return {"n": n, "bias": float(e.mean()), "rmse": float(np.sqrt((e * e).mean())),
            "mae": float(np.abs(e).mean()), "obs_mean": float(obs[ok].mean()), "fc_mean": float(fc[ok].mean())}


def contingency(obs_class, fc_class, n_classes=len(CLASSES)) -> np.ndarray:
    """``table[o, f]``: count of observed class ``o`` forecast as ``f``; ``UNKNOWN`` pairs are dropped."""
    o, f = np.asarray(obs_class, np.int64), np.asarray(fc_class, np.int64)
    ok = (o >= 0) & (f >= 0) & (o < n_classes) & (f < n_classes)
    table = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(table, (o[ok], f[ok]), 1)
    return table


def _ratio(num, den):
    return float(num / den) if den else None


def categorical_scores(table, names=CLASSES) -> dict:
    """Per class (one against the rest): hits ``a``, false alarms ``b``, misses ``c``, correct negatives
    ``d``, hit rate (POD), false-alarm ratio, frequency bias, CSI, ETS and HSS; plus the multi-category
    HSS and accuracy.  A score with an empty denominator is ``None``."""
    table = np.asarray(table, np.int64)
    n = int(table.sum())
    out = {"n": n, "table": table.tolist(), "classes": list(names), "per_class": {}}
    if not n:
        return out
    for k, name in enumerate(names):
        a = int(table[k, k])
        b = int(table[:, k].sum() - a)
        c = int(table[k, :].sum() - a)
        d = n - a - b - c
        chance = (a + b) * (a + c) / n
        out["per_class"][name] = {
            "a": a, "b": b, "c": c, "d": d, "pod": _ratio(a, a + c), "far": _ratio(b, a + b),
            "freq_bias": _ratio(a + b, a + c), "csi": _ratio(a, a + b + c),
            "ets": _ratio(a - chance, a + b + c - chance),
            "hss": _ratio(2.0 * (a * d - b * c), (a + c) * (c + d) + (a + b) * (b + d))}
    correct = int(np.trace(table))
    expected = float((table.sum(axis=1) * table.sum(axis=0)).sum()) / n
    out["accuracy"] = correct / n
    out["hss"] = _ratio(correct - expected, n - expected)
    return out


def osisaf_cell_area_km2(lat) -> np.ndarray:
    """True area (km2) of an OSI SAF 10 km polar-stereographic cell at latitude ``lat``.  The grid has
    true scale at 70 degrees, so the map scale factor is k = (1 + sin 70) / (1 + sin |lat|) and the cell
    covers 100 / k^2 km2 (about 106 at the pole, 93 at 60 degrees, 83 at 50 degrees); spherical approximation."""
    k = (1.0 + np.sin(np.radians(70.0))) / (1.0 + np.sin(np.radians(np.abs(np.asarray(lat, np.float64)))))
    return OSISAF_CELL_KM2 / (k * k)


def iiee(obs_sic, fc_sic, *, threshold=0.15, cell_km2=OSISAF_CELL_KM2) -> dict:
    """Integrated ice-edge error on one grid: area where exactly one of the two fields reaches
    ``threshold`` (over = forecast ice only, under = observed ice only), the observed and forecast
    extents and the extent error (forecast - observed), all in km2.  ``cell_km2`` is one area for every cell
    or an array of per-cell areas.  Cells where either is NaN are dropped."""
    obs, fc = np.asarray(obs_sic, np.float64), np.asarray(fc_sic, np.float64)
    ok = np.isfinite(obs) & np.isfinite(fc)
    o, f = (obs >= threshold) & ok, (fc >= threshold) & ok
    area = np.broadcast_to(np.asarray(cell_km2, np.float64), o.shape)
    over, under = float(area[f & ~o].sum()), float(area[o & ~f].sum())
    obs_ext, fc_ext = float(area[o].sum()), float(area[f].sum())
    return {"cells": int(ok.sum()), "threshold": threshold,
            "cell_km2": float(cell_km2) if np.ndim(cell_km2) == 0 else "per-cell",
            "iiee_km2": over + under, "overestimate_km2": over, "underestimate_km2": under,
            "obs_extent_km2": obs_ext, "fc_extent_km2": fc_ext, "extent_error_km2": fc_ext - obs_ext}


# --------------------------------------------------------------------------- drivers
def score_depth(obs: str, fc, valid, *, quantity="depth", bbox=None, window_h=1.0, var=None, scale=1.0) -> dict:
    """Score snow ``depth`` or ``swe`` (m or m of water) against ``obs`` in {``wis2``, ``snotel``}.

    ``fc`` is a NetCDF path with ``var`` (times ``scale`` to metres), or ``"snodas"`` to cross-verify the
    SNODAS analysis of the valid day.  ``wis2`` has depth only."""
    valid = _utc(valid)
    if obs == "wis2":
        if quantity != "depth":
            raise SnowIceError("SYNOP reports snow depth only; use --obs snotel for SWE")
        rows = read_wis2_snow(valid - timedelta(hours=window_h / 2), valid + timedelta(hours=window_h / 2), bbox)
        rows = {k: v[np.isfinite(rows["snow_depth"])] for k, v in rows.items()}
        # one report per station: the one closest to the valid time
        gap = np.abs((rows["time"] - _np_time(valid)).astype("timedelta64[s]").astype(np.int64))
        order = np.lexsort((gap, rows["station_id"]))
        _, first = np.unique(rows["station_id"][order], return_index=True)
        pick = order[first]
        plat, plon, truth = rows["lat"][pick], rows["lon"][pick], rows["snow_depth"][pick]
    elif obs == "snotel":
        rows = read_snotel(valid, bbox)
        plat, plon = rows["lat"], rows["lon"]
        truth = rows["swe" if quantity == "swe" else "depth"]
    else:
        raise SnowIceError(f"unknown observation source {obs!r}")
    if str(fc) == "snodas":
        swe, dep, head = read_snodas(valid)
        model = snodas_at_points(swe if quantity == "swe" else dep, head, plat, plon)
        label = "snodas"
    else:
        flat, flon, values = read_field(fc, var)
        model = nearest_sample(flat, flon, values, plat, plon) * scale
        label = str(fc)
    out = continuous_scores(truth, model)
    out.update({"schema": "woof.obs.snowice-depth/v1", "obs": obs, "quantity": quantity, "forecast": label,
                "valid": valid.isoformat(), "units": "m" if quantity == "depth" else "m w.e.",
                "bbox": list(bbox) if bbox else None,
                **({"wis2_qc": True} if obs == "wis2" and wis2_qc.enabled() else {})})
    if out["n"]:
        # a depth bias is dominated by deep snow; report the snow-present subset too
        snowy = np.isfinite(truth) & (np.nan_to_num(truth) > 0.0)
        out["obs_snow_only"] = continuous_scores(truth[snowy], model[snowy])
    return out


def score_ptype(fc, valid, *, bbox=None, window_h=1.0, var=None) -> dict:
    """Precipitation-type contingency against SYNOP present weather.  ``fc`` is ``"mrms"`` (the MRMS
    PrecipFlag at the valid time, CONUS) or a NetCDF path whose ``var`` holds class codes 0 none, 1 rain,
    2 snow, 3 mixed."""
    valid = _utc(valid)
    rows = read_wis2_snow(valid - timedelta(hours=window_h / 2), valid + timedelta(hours=window_h / 2), bbox)
    keep = rows["ptype"] != UNKNOWN
    rows = {k: v[keep] for k, v in rows.items()}
    if str(fc) == "mrms":
        lat, lon, grid, scan = read_mrms_ptype(valid)
        model = mrms_at_points(grid, lat, lon, rows["lat"], rows["lon"])
        label, extra = "mrms", {"mrms_scan": str(scan)}
    else:
        flat, flon, values = read_field(fc, var)
        model = np.where(np.isfinite(nearest_sample(flat, flon, values, rows["lat"], rows["lon"])),
                         np.rint(nearest_sample(flat, flon, values, rows["lat"], rows["lon"])), UNKNOWN).astype(np.int8)
        label, extra = str(fc), {}
    out = categorical_scores(contingency(rows["ptype"], model))
    out.update({"schema": "woof.obs.snowice-ptype/v1", "obs": "wis2 land present_weather", "forecast": label,
                "valid": valid.isoformat(), "reports": int(rows["ptype"].size), **extra})
    return out


def score_seaice(fc, valid, *, hemisphere="nh", var=None, threshold=0.15, previous_days=1) -> dict:
    """Sea-ice extent error and IIEE against OSI SAF OSI-401 (daily, 12 UTC) on its 10 km grid.

    ``fc`` is a NetCDF path (``var`` is concentration as a fraction; WRF ``SEAICE``, MPAS ``iceAreaCell``),
    sampled nearest-neighbour onto the OSI SAF grid, or ``"persistence"``: the OSI SAF field
    ``previous_days`` earlier, a baseline any forecast should beat."""
    valid = _utc(valid)
    lat, lon, obs, path = read_osisaf_sic(valid, hemisphere)
    if str(fc) == "persistence":
        _, _, model, _ = read_osisaf_sic(valid - timedelta(days=previous_days), hemisphere)
        label = f"persistence-{previous_days}d"
    else:
        flat, flon, values = read_field(fc, var)
        model = nearest_sample(flat, flon, values, lat.reshape(-1), lon.reshape(-1), max_km=60.0).reshape(lat.shape)
        label = str(fc)
    out = iiee(obs, model, threshold=threshold, cell_km2=osisaf_cell_area_km2(lat))
    out.update({"schema": "woof.obs.snowice-seaice/v1", "obs": "OSI SAF OSI-401", "forecast": label,
                "valid": valid.isoformat(), "hemisphere": hemisphere})
    return out


# --------------------------------------------------------------------------- CLI
def _bbox(text):
    if not text:
        return None
    parts = [float(x) for x in re.split(r"[,\s]+", text.strip())]
    if len(parts) != 4:
        raise ValueError("--bbox is SOUTH,NORTH,WEST,EAST")
    return tuple(parts)


def _emit(record: dict, out) -> int:
    text = json.dumps(record, indent=2, sort_keys=True, default=str)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _run(args) -> int:
    try:
        if args.snowice_command == "depth":
            rec = score_depth(args.obs, args.fc, args.valid, quantity=args.quantity, bbox=_bbox(args.bbox),
                              window_h=args.window_h, var=args.var, scale=args.scale)
        elif args.snowice_command == "ptype":
            rec = score_ptype(args.fc, args.valid, bbox=_bbox(args.bbox), window_h=args.window_h, var=args.var)
        else:
            rec = score_seaice(args.fc, args.valid, hemisphere=args.hemisphere, var=args.var,
                               threshold=args.threshold)
    except (SnowIceError, ValueError, OSError) as error:
        import sys
        print(f"woof obs snowice {args.snowice_command}: {error}", file=sys.stderr)
        return 1
    return _emit(rec, args.out)


def register_cli(obs_sub) -> None:
    """``woof obs snowice {depth,ptype,seaice}``: score a forecast field, or a product, against snow and ice observations."""
    top = obs_sub.add_parser("snowice", help="snow depth/SWE, precipitation-type and sea-ice verification")
    sub = top.add_subparsers(dest="snowice_command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--valid", required=True, help="valid time, ISO 8601 UTC")
    common.add_argument("--var", help="variable in the forecast file")
    common.add_argument("--out", help="write the JSON record here")
    d = sub.add_parser("depth", parents=[common], help="bias/RMSE/MAE of snow depth or SWE against SYNOP or SNOTEL")
    d.add_argument("--obs", choices=("wis2", "snotel"), required=True,
                   help="the observations: SYNOP reports from WIS2, or SNOTEL stations")
    d.add_argument("--quantity", choices=("depth", "swe"), default="depth",
                   help="snow depth, or snow water equivalent (default: %(default)s)")
    d.add_argument("--fc", required=True, help="forecast NetCDF, or 'snodas' to cross-verify the SNODAS analysis")
    d.add_argument("--scale", type=float, default=1.0, help="factor taking the forecast variable to metres")
    d.add_argument("--bbox", help="SOUTH,NORTH,WEST,EAST")
    d.add_argument("--window-h", type=float, default=1.0, help="SYNOP window width in hours")
    p = sub.add_parser("ptype", parents=[common], help="precipitation-type contingency, HSS and ETS against SYNOP")
    p.add_argument("--fc", required=True, help="forecast NetCDF of class codes, or 'mrms'")
    p.add_argument("--bbox", help="SOUTH,NORTH,WEST,EAST")
    p.add_argument("--window-h", type=float, default=1.0, help="SYNOP window width in hours")
    s = sub.add_parser("seaice", parents=[common], help="extent error and IIEE against OSI SAF OSI-401")
    s.add_argument("--fc", required=True, help="forecast NetCDF (concentration fraction) or 'persistence'")
    s.add_argument("--hemisphere", choices=("nh", "sh"), default="nh",
                   help="northern or southern hemisphere (default: %(default)s)")
    s.add_argument("--threshold", type=float, default=0.15,
                   help="ice concentration from which a cell counts as ice (default: %(default)s)")
    for parser in (d, p, s):
        parser.set_defaults(func=_run)


__all__ = ["CLASSES", "SnowIceError", "categorical_scores", "continuous_scores", "contingency", "iiee",
           "mrms_flag_class", "osisaf_cell_area_km2", "present_weather_class", "read_mrms_ptype", "read_osisaf_sic", "read_snodas",
           "read_snotel", "read_wis2_snow", "register_cli", "score_depth", "score_ptype", "score_seaice"]
