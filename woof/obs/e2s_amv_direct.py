"""Geostationary AMVs read from the producers' open archives for the Earth2Studio ``satwnd`` stream (opt-in).

The WIS2 Global Cache carries no GOES or Himawari atmospheric motion vectors,
and no GK-2A AMV subset (see :mod:`woof.obs.wis2_e2s`). This module reads them
in place, from the source.coop GOES point stores and NOAA's Open Data
Dissemination buckets, and
lays them out like :func:`woof.obs.wis2_e2s.amv_arrays`, so that
:func:`woof.obs.wis2_e2s.satwnd_frame` writes them into the same
``NNJAObsSatwnd`` wide frame. Opt-in: ``woof obs wis2 e2s --amv-direct
goes,himawari`` and ``woof fetch --earth2-amv goes,himawari``.

Sources (read 2026-12-18):

``goes``      GOES-R ABI L2 Derived Motion Winds, full disk, hourly, NESDIS, read
              in place from ``bkr/geo/goes{18,19}_l2_points.icechunk`` (groups
              ``dmw_f_c02/c07/c08/c09/c10/c14`` and ``dmwv_f_c08``: every file's
              rows appended along one dimension, ``wind_file_index`` pointing at
              the file). The user approved these stores for DMW (2026-12-18), as
              for GLM; other GOES data comes only from ``bkr/geo/virtualized/``.
              The stores are materialised unchanged from NOAA's buckets: NOAA
              NODD licence, "open to the public and can be used as desired";
              attribution requested; no implied endorsement; modified data may
              not be presented as original. Only DQF 0 winds are present, and
              they carry no quality indicator.
``goes-nodd`` The same winds from the NetCDF files in
              ``s3://noaa-goes{16,17,18,19}/ABI-L2-DMWF`` and ``ABI-L2-DMWVF``: a
              fallback for hours the stores do not hold yet.
``himawari``  Himawari-8/9 AHI NESDIS Enterprise Derived Motion Winds (NDMW), full
              disk (``s3://noaa-himawari{8,9}/AHI-L2-FLDK-Winds``), the HH:00 slot
              of each hour (NCEP's JMA feed is hourly too). Licence: produced from
              JMA data that NOAA "has rights to distribute freely and openly";
              NOAA and JMA request attribution, no implied endorsement, and
              modified data may not be presented as original. Not JMA's own AMVs.

GK-2A: no open AMV source. ``noaa-gk2a-pds`` holds AMI L1B only, and KMA's L2
AMV needs an NMSC / API-hub key. HealDA has no type rule for GK-2A (SAID 524)
either, so it would drop the winds. JMA's own AMVs are on the GTS but not in
the WIS2 archive; HimawariCloud needs registration. ``bkr/geo/virtualized/``
has no DMW; the source.coop stores have no Himawari winds.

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
- GOES: DQF 0 (the products hold no other value).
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

SOURCES = ("goes", "himawari")  # the default set; "goes-nodd" reads the GOES files from NOAA's buckets instead
KNOWN_SOURCES = SOURCES + ("goes-nodd",)
STORE_BUCKET, STORE_REGION = "us-west-2.opendata.source.coop", "us-west-2"
GOES_STORE = "bkr/geo/goes{number}_l2_points.icechunk"
GOES_GROUPS = ("dmw_f_c14", "dmw_f_c02", "dmw_f_c07", "dmw_f_c08", "dmw_f_c09", "dmw_f_c10", "dmwv_f_c08")
GOES_POINT_COLUMNS = ("time", "latitude", "longitude", "wind_speed", "wind_direction", "pressure",
                      "local_zenith_angle", "data_quality_flag")
USER_AGENT = "woof-obs"
GOES_SATELLITES = {16: 270, 17: 271, 18: 272, 19: 273}  # bucket number -> BUFR SAID
HIMAWARI_SATELLITES = {8: 173, 9: 174}
GOES_PRODUCTS = ("ABI-L2-DMWF", "ABI-L2-DMWVF")
HIMAWARI_PRODUCT = "AHI-L2-FLDK-Winds"
J2000 = np.datetime64("2000-01-01T12:00:00", "s")  # ABI time origin; no leap seconds, as the files count
FETCH_WORKERS = 4
LICENCES = {
    "goes": "NOAA GOES-R ABI L2 DMW via NOAA Open Data Dissemination (NODD), read from the bkr/geo Source "
            "Cooperative point stores: open to the public and can be used as desired; NOAA requests attribution, no "
            "implied endorsement, modified data not presented as original",
    "goes-nodd": "NOAA Open Data Dissemination (NODD): open to the public and can be used as desired; NOAA requests "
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


def _goes_winds(said, platform, band, cloudy, seconds, lat, lon, spd, wdir, p_hpa, zenith, dqf, *, lo, hi, box,
                counts: Counter) -> dict:
    """The kept winds of one DMW(V) file's columns (the NetCDF file and the point store share this)."""
    label = "e2s_amvd_goes"
    mapped = goes_subset(band, cloudy)
    if said is None or mapped is None:
        counts[f"{label}_{platform}_band_{band}_unmapped"] += seconds.size
        return empty()
    when = np.full(seconds.size, np.datetime64("NaT", "s"), "datetime64[s]")
    good_t = np.isfinite(seconds) & (seconds > 0)
    when[good_t] = J2000 + np.round(seconds[good_t]).astype("timedelta64[s]")
    arrays = {"time": when, "lat": lat, "lon": lon, "spd": spd, "wdir": wdir}
    keep, p = _keep(arrays, dqf == 0, counts, label, lo=lo, hi=hi, box=box, p_hpa=p_hpa, qi_screen=None)
    return _rows(arrays, keep, p, said, mapped, zenith, np.full(keep.size, np.nan), counts)


def read_goes_dmw(data: bytes, name: str, *, lo, hi, box, counts: Counter) -> dict:
    """The kept winds of one ABI-L2-DMW(V)F NetCDF file (bytes), as NOAA's buckets hold it."""
    import netCDF4  # noqa: PLC0415
    with netCDF4.Dataset(name, memory=data) as f:
        if "nMeasures" not in f.dimensions or len(f.dimensions["nMeasures"]) == 0:
            counts["e2s_amvd_goes_empty_file"] += 1
            return empty()
        platform = str(getattr(f, "platform_ID", ""))
        match = re.fullmatch(r"G(\d\d)", platform)
        said = GOES_SATELLITES.get(int(match.group(1))) if match else None
        band = int(np.asarray(f["band_id"][...]).ravel()[0])
        cloudy = int(np.asarray(f["target_type"][...]).ravel()[0]) == 1
        return _goes_winds(said, platform, band, cloudy, _filled(f["time"]), _filled(f["lat"]), _filled(f["lon"]),
                           _filled(f["wind_speed"]), _filled(f["wind_direction"]), _filled(f["pressure"]),
                           _filled(f["local_zenith_angle"]), _filled(f["DQF"], float), lo=lo, hi=hi, box=box,
                           counts=counts)


# ----------------------------------------------------------------------------- the point stores
def open_goes_store(number: int):
    """The root group of ``bkr/geo/goes{number}_l2_points.icechunk`` (read-only, anonymous), or None."""
    import icechunk  # noqa: PLC0415
    import zarr  # noqa: PLC0415
    storage = icechunk.s3_storage(bucket=STORE_BUCKET, prefix=GOES_STORE.format(number=number), region=STORE_REGION,
                                  anonymous=True)
    try:
        repo = icechunk.Repository.open(storage)
    except Exception:  # noqa: BLE001 - no store for this satellite
        return None
    return zarr.open_group(repo.readonly_session(branch="main").store, mode="r")


class _Rows:
    """First-row lookups in a group's ``wind_file_index`` (rows are appended file by file, so it never falls).

    Reads whole chunks and keeps them, so the files of one window cost a few chunk reads.
    """

    def __init__(self, index):
        self.index, self.size = index, int(index.shape[0])
        self.step = int(index.chunks[0])
        self.cache: dict[int, np.ndarray] = {}

    def chunk(self, c: int) -> np.ndarray:
        if c not in self.cache:
            self.cache[c] = np.asarray(self.index[c * self.step:min((c + 1) * self.step, self.size)])
        return self.cache[c]

    def first(self, k: int) -> int:
        """The first row whose file index is at least ``k`` (``size`` if none)."""
        lo, hi = 0, -(-self.size // self.step)  # chunks; find the first whose last value >= k
        while lo < hi:
            mid = (lo + hi) // 2
            if self.chunk(mid)[-1] >= k:
                hi = mid
            else:
                lo = mid + 1
        if lo * self.step >= self.size:
            return self.size
        return lo * self.step + int(np.searchsorted(self.chunk(lo), k, side="left"))


def _runs(indices) -> list[tuple[int, int]]:
    """Sorted file indices as ``[first, last]`` runs of consecutive numbers."""
    runs = []
    for k in sorted(int(i) for i in indices):
        if runs and k == runs[-1][1] + 1:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    return [tuple(r) for r in runs]


def read_goes_points(group, number: int, *, lo, hi, box, counts: Counter) -> dict:
    """The kept winds of one ``dmw[v]_f_c<band>`` group whose files' scans overlap the window (+-1 h)."""
    said = GOES_SATELLITES.get(number)
    bounds = np.asarray(group["time_bounds"][:], float)
    start = J2000 + np.round(np.nan_to_num(bounds[:, 0], nan=-1e12)).astype("timedelta64[s]")
    end = J2000 + np.round(np.nan_to_num(bounds[:, 1], nan=-1e12)).astype("timedelta64[s]")
    pad = np.timedelta64(1, "h")
    wanted = np.nonzero((end >= lo - pad) & (start <= hi + pad))[0]
    counts["e2s_amvd_goes_files"] += wanted.size
    if wanted.size == 0:
        return empty()
    bands = np.asarray(group["band_id"][:]).reshape(bounds.shape[0], -1)[:, 0]
    targets = np.asarray(group["target_type"][:]).ravel()
    if bands.size != bounds.shape[0] or targets.size != bounds.shape[0]:
        raise ValueError(f"{group.path}: band_id / target_type are not one per file")
    rows = _Rows(group["wind_file_index"])
    parts = []
    for first, last in _runs(wanted):
        a, b = rows.first(first), rows.first(last + 1)
        if b <= a:
            continue
        cols = {name: _filled_zarr(group[name], a, b) for name in GOES_POINT_COLUMNS}
        index = np.asarray(group["wind_file_index"][a:b])
        if index.size and (index[0] < first or index[-1] > last or np.any(np.diff(index) < 0)):
            raise ValueError(f"{group.path}: wind_file_index is not ordered by file; cannot slice the store")
        for k in range(first, last + 1):
            lo_k, hi_k = np.searchsorted(index, k, "left"), np.searchsorted(index, k, "right")
            if hi_k == lo_k:
                counts["e2s_amvd_goes_empty_file"] += 1
                continue
            c = {name: v[lo_k:hi_k] for name, v in cols.items()}
            parts.append(_goes_winds(said, f"G{number}", int(bands[k]), int(targets[k]) == 1, c["time"],
                                     c["latitude"], c["longitude"], c["wind_speed"], c["wind_direction"],
                                     c["pressure"], c["local_zenith_angle"], c["data_quality_flag"], lo=lo, hi=hi,
                                     box=box, counts=counts))
    return concat(parts)


def _filled_zarr(array, a: int, b: int) -> np.ndarray:
    """Rows ``a:b`` of a point column as float, its fill value as NaN.

    A float column's fill is the array's own (NaN in the stores); an integer
    column's is its numeric ``_FillValue`` attribute (``data_quality_flag``'s
    -128). An integer array's own fill value (0) is a real value there.
    """
    raw = np.asarray(array[a:b])
    values = raw.astype(float)
    if raw.dtype.kind == "f":
        fill = array.fill_value
        fill = None if fill is None or float(fill) == 0.0 else fill  # zarr's default 0.0 is no fill
    else:
        fill = np.asarray(array.attrs.get("_FillValue", np.nan), dtype=object).ravel()
        fill = fill[0] if fill.size == 1 and isinstance(fill[0], (int, float, np.integer, np.floating)) else None
    if fill is not None and np.isfinite(float(fill)):
        values[raw == fill] = np.nan
    return values


def goes_store_arrays(lo, hi, box, counts: Counter, *, open_store=open_goes_store) -> dict:
    """The kept GOES winds of every satellite's point store and full-disk DMW group in the window."""
    parts = []
    for number in GOES_SATELLITES:
        root = open_store(number)
        if root is None:
            counts[f"e2s_amvd_goes{number}_no_store"] += 1
            continue
        names = {name for name, _ in root.groups()}
        for name in GOES_GROUPS:
            if name in names:
                parts.append(read_goes_points(root[name], number, lo=lo, hi=hi, box=box, counts=counts))
    return concat(parts)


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
        if source == "goes-nodd":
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
            raise ValueError(f"no bucket listing for AMV source {source!r}")
    return out


def amv_arrays(start, end, box, counts: Counter, sources=SOURCES, *, get=_get, workers: int = FETCH_WORKERS,
               open_store=open_goes_store) -> dict:
    """The kept winds of ``sources`` in the window, as :func:`woof.obs.wis2_e2s.amv_arrays` lays them out.

    Adds ``subset``, the NCEP dump subset of each wind. ``goes`` reads the
    point stores in place; ``goes-nodd`` and ``himawari`` fetch files
    ``workers`` at a time and decode them one at a time. Nothing is written to disk.
    """
    unknown = sorted(set(sources) - set(KNOWN_SOURCES))
    if unknown:
        raise ValueError(f"unknown AMV source(s) {unknown}; known: {', '.join(KNOWN_SOURCES)}")
    if "goes" in sources and "goes-nodd" in sources:
        raise ValueError("give goes or goes-nodd, not both: they hold the same GOES winds")
    lo, hi = wis2._window(start, end)
    parts = []
    for source in sources:
        if source == "goes":
            parts.append(goes_store_arrays(lo, hi, box, counts, open_store=open_store))
            continue
        listed = files(source, lo, hi, get)
        label = "goes" if source == "goes-nodd" else source
        counts[f"e2s_amvd_{label}_files"] += len(listed)
        reader = read_goes_dmw if source == "goes-nodd" else read_himawari_ndmw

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


__all__ = ["KNOWN_SOURCES", "LICENCES", "SOURCES", "amv_arrays", "files", "goes_store_arrays", "goes_subset",
           "himawari_subset", "hour_keys", "list_keys", "merge", "open_goes_store", "read_goes_dmw", "read_goes_points",
           "read_himawari_ndmw"]
