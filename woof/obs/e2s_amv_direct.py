"""Geostationary AMVs read from the producers' open archives for the Earth2Studio ``satwnd`` stream (opt-in).

The WIS2 Global Cache carries no GOES or Himawari atmospheric motion vectors,
and no GK-2A AMV subset (see :mod:`woof.obs.wis2_e2s`). This module reads them
in place, one file at a time, from NOAA's Open Data Dissemination buckets and
lays them out like :func:`woof.obs.wis2_e2s.amv_arrays`, so that
:func:`woof.obs.wis2_e2s.satwnd_frame` writes them into the same
``NNJAObsSatwnd`` wide frame. Opt-in: ``woof obs wis2 e2s --amv-direct
goes,himawari`` and ``woof fetch --earth2-amv goes,himawari``.

Sources (read 2026-12-18):

``goes``      GOES-R ABI L2 Derived Motion Winds, full disk, hourly
              (``s3://noaa-goes{16,17,18,19}/ABI-L2-DMWF`` and ``ABI-L2-DMWVF``),
              NESDIS. Licence: NOAA NODD, "open to the public and can be used as
              desired"; attribution requested; no implied endorsement; modified
              data may not be presented as original. Only DQF 0 winds are present
              in the files, and they carry no quality indicator.
``himawari``  Himawari-8/9 AHI NESDIS Enterprise Derived Motion Winds (NDMW), full
              disk (``s3://noaa-himawari{8,9}/AHI-L2-FLDK-Winds``), the HH:00 slot
              of each hour (NCEP's JMA feed is hourly too). Licence: produced from
              JMA data that NOAA "has rights to distribute freely and openly";
              NOAA and JMA request attribution, no implied endorsement, and
              modified data may not be presented as original. Not JMA's own AMVs.

GK-2A: no open AMV source. ``noaa-gk2a-pds`` holds AMI L1B only, and KMA's L2
AMV needs an NMSC / API-hub key. HealDA has no type rule for GK-2A (SAID 524)
either, so it would drop the winds. JMA's own AMVs are on the GTS but not in
the WIS2 archive; HimawariCloud needs registration. The source.coop stores have
no DMW under ``bkr/geo/virtualized/``; the DMW groups in
``bkr/geo/goes1x_l2_points.icechunk`` are not read (GOES comes only from
``virtualized/``).

NCEP dump subsets (HealDA types a wind by subset, SAID and SWCM;
``healda.observations.preprocessing.satwnd_gsi_types``), as the NNJA archive
files these producers' winds:

=======================  ==========  ====  ===================================
product                  subset      SWCM  GSI type (HealDA)
=======================  ==========  ====  ===================================
ABI C14 (11.2 um)        NC005030    1     245
ABI C02 (0.64 um)        NC005032    2     251
ABI C07 (3.9 um)         NC005039    1     240
ABI C08-C10 cloud top    NC005034    3     246
ABI C08-C10 clear sky    NC005031    5     247 (a layer wind; HealDA drops it)
AHI C14 / C13 cloud top  NC005044    1     252
AHI C03 (0.64 um)        NC005045    2     242
AHI C08-C10 cloud top    NC005046    3     250
AHI C08-C10 clear sky    NC005046    5     250 (a layer wind; HealDA drops it)
=======================  ==========  ====  ===================================

Quality control:
- GOES: DQF 0 (the files hold no other value).
- Himawari: the internal flag 0 and a quality index without forecast (QINF) of
  at least :data:`woof.obs.wis2.AMV_QI_MIN`, the WIS2 rule.
- Both: an assigned pressure within :data:`woof.obs.wis2.AMV_PRESSURE_BOUNDS`,
  :func:`woof.obs.wis2._wind_ok`'s wind checks, a finite position and time, the
  window and the box.

Every drop is counted in the receipt under ``e2s_amvd_*``.
"""
from __future__ import annotations

import re
import time as _time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from woof.obs import wis2

SOURCES = ("goes", "himawari")
USER_AGENT = "woof-obs"
GOES_SATELLITES = {16: 270, 17: 271, 18: 272, 19: 273}  # bucket number -> BUFR SAID
HIMAWARI_SATELLITES = {8: 173, 9: 174}
GOES_PRODUCTS = ("ABI-L2-DMWF", "ABI-L2-DMWVF")
HIMAWARI_PRODUCT = "AHI-L2-FLDK-Winds"
J2000 = np.datetime64("2000-01-01T12:00:00", "s")  # ABI time origin; no leap seconds, as the files count
FETCH_WORKERS = 4
LICENCES = {
    "goes": "NOAA Open Data Dissemination (NODD): open to the public and can be used as desired; NOAA requests "
            "attribution, no implied endorsement, modified data not presented as original",
    "himawari": "JMA Himawari data distributed by NOAA NODD (NESDIS NDMW winds): free and open; NOAA and JMA "
                "request attribution, no implied endorsement, modified data not presented as original",
}
ARRAY_KEYS = ("time", "lat", "lon", "p", "u", "v", "said", "method", "height_method", "zenith", "qi", "imager",
              "subset")


def goes_subset(band: int, cloudy: bool) -> tuple[str, int] | None:
    """(NCEP subset, SWCM) of an ABI DMW band and target type, or None."""
    if band == 14:
        return "NC005030", 1
    if band == 2:
        return "NC005032", 2
    if band == 7:
        return "NC005039", 1
    if band in (8, 9, 10):
        return ("NC005034", 3) if cloudy else ("NC005031", 5)
    return None


def himawari_subset(band: int, cloudy: bool) -> tuple[str, int] | None:
    """(NCEP subset, SWCM) of an AHI NDMW band and target type, or None."""
    if band in (13, 14) and cloudy:
        return "NC005044", 1
    if band == 3 and cloudy:
        return "NC005045", 2
    if band in (8, 9, 10):
        return ("NC005046", 3) if cloudy else ("NC005046", 5)
    return None


def empty() -> dict:
    out = {k: np.zeros(0) for k in ARRAY_KEYS}
    out["time"] = np.zeros(0, "datetime64[s]")
    out["imager"] = np.zeros(0, object)
    out["subset"] = np.zeros(0, object)
    return out


def concat(parts) -> dict:
    parts = [p for p in parts if p["time"].size]
    if not parts:
        return empty()
    return {k: np.concatenate([p[k] for p in parts]) for k in ARRAY_KEYS}


def _filled(variable, dtype=float):
    values = variable[...]
    if np.ma.isMaskedArray(values):
        values = values.astype(dtype).filled(np.nan) if np.dtype(dtype).kind == "f" else values.filled(-999)
    return np.asarray(values, dtype)


def _keep(arrays, ok, counts, label, *, lo, hi, box, p_hpa, qi_screen):
    """Shared screens; ``ok`` is the product's own quality gate."""
    t, lat, lon, spd, wdir = arrays["time"], arrays["lat"], arrays["lon"], arrays["spd"], arrays["wdir"]
    n = t.size
    counts[f"{label}_in_file"] += n
    counts[f"{label}_product_flag_bad"] += int((~ok).sum())
    finite = np.isfinite(lat) & np.isfinite(lon) & ~np.isnat(t)
    counts[f"{label}_position_or_time_missing"] += int((ok & ~finite).sum())
    keep = ok & finite
    in_window = keep & (t >= lo) & (t <= hi)
    counts[f"{label}_outside_window"] += int((keep & ~in_window).sum())
    keep = in_window
    s, n_, w, e = box
    lon180 = (np.where(np.isfinite(lon), lon, 0.0) + 180.0) % 360.0 - 180.0
    inside = (lat >= s) & (lat <= n_) & (lon180 >= w) & (lon180 <= e)
    counts[f"{label}_outside_box"] += int((keep & ~inside).sum())
    keep &= inside
    if qi_screen is not None:
        qi = qi_screen
        no_qi = keep & ~np.isfinite(qi)
        low = keep & np.isfinite(qi) & (qi < wis2.AMV_QI_MIN)
        counts[f"{label}_qi_missing"] += int(no_qi.sum())
        counts[f"{label}_qi_below_minimum"] += int(low.sum())
        keep &= ~no_qi & ~low
    p = p_hpa * 100.0
    bad_p = keep & ~(np.isfinite(p) & (p >= wis2.AMV_PRESSURE_BOUNDS[0]) & (p <= wis2.AMV_PRESSURE_BOUNDS[1]))
    counts[f"{label}_pressure_out_of_bounds"] += int(bad_p.sum())
    keep &= ~bad_p
    keep &= wis2._wind_ok(np.where(keep, spd, np.nan), np.where(keep, wdir, np.nan), counts, label)
    return keep, p


def read_goes_dmw(data: bytes, name: str, *, lo, hi, box, counts: Counter) -> dict:
    """The kept winds of one ABI-L2-DMW(V)F file (bytes)."""
    import netCDF4  # noqa: PLC0415
    label = "e2s_amvd_goes"
    with netCDF4.Dataset(name, memory=data) as f:
        if "nMeasures" not in f.dimensions or len(f.dimensions["nMeasures"]) == 0:
            counts[f"{label}_empty_file"] += 1
            return empty()
        platform = str(getattr(f, "platform_ID", ""))
        match = re.fullmatch(r"G(\d\d)", platform)
        said = GOES_SATELLITES.get(int(match.group(1))) if match else None
        band = int(np.asarray(f["band_id"][...]).ravel()[0])
        cloudy = int(np.asarray(f["target_type"][...]).ravel()[0]) == 1
        mapped = goes_subset(band, cloudy)
        if said is None or mapped is None:
            counts[f"{label}_{platform}_band_{band}_unmapped"] += len(f.dimensions["nMeasures"])
            return empty()
        seconds = _filled(f["time"])
        when = np.full(seconds.size, np.datetime64("NaT", "s"), "datetime64[s]")
        good_t = np.isfinite(seconds) & (seconds > 0)
        when[good_t] = J2000 + np.round(seconds[good_t]).astype("timedelta64[s]")
        arrays = {"time": when, "lat": _filled(f["lat"]), "lon": _filled(f["lon"]),
                  "spd": _filled(f["wind_speed"]), "wdir": _filled(f["wind_direction"])}
        dqf = _filled(f["DQF"], float)
        keep, p = _keep(arrays, dqf == 0, counts, label, lo=lo, hi=hi, box=box, p_hpa=_filled(f["pressure"]),
                        qi_screen=None)
        zenith = _filled(f["local_zenith_angle"])
    return _rows(arrays, keep, p, said, mapped, zenith, np.full(keep.size, np.nan), counts)


def read_himawari_ndmw(data: bytes, name: str, *, lo, hi, box, counts: Counter) -> dict:
    """The kept winds of one NDMW-AHI file (bytes)."""
    import netCDF4  # noqa: PLC0415
    label = "e2s_amvd_himawari"
    match = re.search(r"NDMW-AHI-C(\d\d)(CT|CS)_.*_h(\d\d)_", name)
    if not match:
        counts[f"{label}_unknown_file"] += 1
        return empty()
    band, cloudy, said = int(match.group(1)), match.group(2) == "CT", HIMAWARI_SATELLITES.get(int(match.group(3)))
    mapped = himawari_subset(band, cloudy)
    with netCDF4.Dataset(name, memory=data) as f:
        if "BufferSize" not in f.dimensions or len(f.dimensions["BufferSize"]) == 0:
            counts[f"{label}_empty_file"] += 1
            return empty()
        if said is None or mapped is None:
            counts[f"{label}_band_{band}_{match.group(2)}_unmapped"] += len(f.dimensions["BufferSize"])
            return empty()
        seconds = _filled(f["Time"])
        when = np.full(seconds.size, np.datetime64("NaT", "s"), "datetime64[s]")
        good_t = np.isfinite(seconds) & (seconds > 0)
        when[good_t] = seconds[good_t].astype("int64").astype("datetime64[s]")
        arrays = {"time": when, "lat": _filled(f["Latitude"]), "lon": _filled(f["Longitude"]),
                  "spd": _filled(f["Wind_Speed"]), "wdir": _filled(f["Wind_Dir"])}
        flag = _filled(f["Flag"])
        qinf = _filled(f["QINF"])
        qinf[(qinf < 0) | (qinf > 100)] = np.nan
        keep, p = _keep(arrays, flag == 0, counts, label, lo=lo, hi=hi, box=box, p_hpa=_filled(f["MedianPress"]),
                        qi_screen=qinf)
        zenith = _filled(f["SatZen"])
    return _rows(arrays, keep, p, said, mapped, zenith, qinf, counts)


def _rows(arrays, keep, p, said, mapped, zenith, qi, counts):
    rows = np.nonzero(keep)[0]
    subset, method = mapped
    counts[f"e2s_amvd_{said}_{subset}"] += rows.size
    u, v = wis2.wind_components(arrays["spd"][rows], arrays["wdir"][rows])
    n = rows.size
    return {"time": arrays["time"][rows], "lat": arrays["lat"][rows], "lon": arrays["lon"][rows], "p": p[rows],
            "u": u, "v": v, "said": np.full(n, float(said)), "method": np.full(n, float(method)),
            "height_method": np.full(n, np.nan), "zenith": zenith[rows], "qi": qi[rows],
            "imager": np.full(n, None, object), "subset": np.full(n, subset, object)}


# ----------------------------------------------------------------------------- the buckets
def _get(url: str, *, attempts: int = 4) -> bytes:
    last = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}),
                                        timeout=300) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                raise FileNotFoundError(url) from error
            last = error
        except OSError as error:  # URLError, timeouts, short reads
            last = error
        _time.sleep(2.0 ** attempt)
    raise OSError(f"{url}: {last}")


def list_keys(bucket: str, prefix: str, get=_get) -> list[str]:
    """Object keys under ``prefix`` in a public NODD bucket (anonymous ListObjectsV2)."""
    keys, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
        try:
            text = get(f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(query)}").decode()
        except FileNotFoundError:  # a bucket that does not exist (an old satellite)
            return []
        keys += re.findall(r"<Key>([^<]+)</Key>", text)
        more = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not more:
            return keys
        token = more.group(1)


def hours(lo, hi):
    """Each whole hour from the one holding ``lo`` to the one holding ``hi``."""
    first = lo.astype("datetime64[h]")
    return [first + np.timedelta64(k, "h") for k in range(int((hi.astype("datetime64[h]") - first).astype(int)) + 1)]


def files(source: str, lo, hi, get=_get) -> list[tuple[str, str]]:
    """``(bucket, key)`` of every file of ``source`` whose scan starts within an hour of the window."""
    out = []
    for hour in hours(lo, hi):
        stamp = hour.astype(object)
        if source == "goes":
            doy = stamp.timetuple().tm_yday
            for number in GOES_SATELLITES:
                bucket = f"noaa-goes{number}"
                for product in GOES_PRODUCTS:
                    keys = list_keys(bucket, f"{product}/{stamp.year}/{doy:03d}/{stamp.hour:02d}/", get)
                    out += [(bucket, k) for k in keys if k.endswith(".nc")]
        elif source == "himawari":
            for number in HIMAWARI_SATELLITES:
                bucket = f"noaa-himawari{number}"
                prefix = f"{HIMAWARI_PRODUCT}/{stamp:%Y/%m/%d/%H}00/"
                out += [(bucket, k) for k in list_keys(bucket, prefix, get) if k.endswith(".nc")]
        else:
            raise ValueError(f"unknown AMV source {source!r}; known: {', '.join(SOURCES)}")
    return out


def amv_arrays(start, end, box, counts: Counter, sources=SOURCES, *, get=_get, workers: int = FETCH_WORKERS) -> dict:
    """The kept winds of ``sources`` in the window, as :func:`woof.obs.wis2_e2s.amv_arrays` lays them out.

    Adds ``subset``, the NCEP dump subset of each wind. Files are fetched
    ``workers`` at a time and decoded one at a time; nothing is written to disk.
    """
    lo, hi = wis2._window(start, end)
    parts = []
    for source in sources:
        listed = files(source, lo, hi, get)
        counts[f"e2s_amvd_{source}_files"] += len(listed)
        reader = read_goes_dmw if source == "goes" else read_himawari_ndmw

        def fetch(item):
            bucket, key = item
            return key, get(f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key)}")

        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            for key, data in pool.map(fetch, listed):
                parts.append(reader(data, key.rsplit("/", 1)[-1], lo=lo, hi=hi, box=box, counts=counts))
                del data
    return concat(parts)


def hour_keys(said, subset, when) -> np.ndarray:
    """``(SAID, subset, hour)`` of each wind, as strings: the unit the dedupe rules keep or drop."""
    hour = np.asarray(when, "datetime64[s]").astype("datetime64[h]").astype(np.int64)
    return np.array([f"{int(s)}|{b}|{h}" for s, b, h in zip(np.nan_to_num(np.asarray(said, float), nan=-1), subset,
                                                             hour)], dtype=object)


def merge(primary: dict, direct: dict, counts: Counter) -> dict:
    """``primary`` (WIS2) winds plus each ``direct`` wind whose (SAID, subset, hour) ``primary`` lacks.

    The producer's own feed through WIS2 wins wherever it has that satellite's
    product in that hour; the direct archive fills the rest. A wind is never
    matched one-to-one across producers (their tracking, heights and times
    differ), so a whole satellite-product-hour is kept from one source.
    """
    from woof.obs import wis2_e2s  # noqa: PLC0415
    if not direct["time"].size:
        return primary
    p_subset = np.array([wis2_e2s.amv_subset(int(s), int(m) if np.isfinite(m) else -1, i)
                         for s, m, i in zip(primary["said"], primary["method"], primary["imager"])], dtype=object)
    seen = set(hour_keys(primary["said"], p_subset, primary["time"]).tolist())
    keys = hour_keys(direct["said"], direct["subset"], direct["time"])
    fresh = np.array([k not in seen for k in keys], bool)
    counts["e2s_amvd_dropped_wis2_has_satellite_hour"] += int((~fresh).sum())
    counts["e2s_amvd_kept"] += int(fresh.sum())
    primary = dict(primary, subset=p_subset)
    return concat([primary, {k: v[fresh] for k, v in direct.items()}])


__all__ = ["LICENCES", "SOURCES", "amv_arrays", "files", "goes_subset", "himawari_subset", "hour_keys", "list_keys",
           "merge", "read_goes_dmw", "read_himawari_ndmw"]
