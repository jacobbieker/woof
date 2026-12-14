"""Flash-to-stroke scale: satellite total-lightning flashes in ground-network CG units.

GSI's lightning proxy (``convert_lghtn2ref``, the opt-in ``gsi_lightning``
adapter) maps a cloud-to-ground STROKE count per analysis cell through a
30-entry table tuned on NLDN.  GLM and MTG LI count total-lightning FLASHES
(cloud-to-ground and intra-cloud), with their own detection efficiency.  The
adapter's ``--scale`` multiplies the flash count before the table; this
module measures that factor from public data instead of leaving it at 1.

The method (``python -m woof.obs.lightning_calibration fit-glm``)
-----------------------------------------------------------------
* **Ground truth:** NCEI's daily NLDN tile counts
  (``https://www.ncei.noaa.gov/pub/data/swdi/database-csv/v2/nldn-tiles-YYYYMM.csv.gz``):
  Vaisala NLDN "lightning strikes" per 0.1 degree tile per UTC day, public.
  NLDN's point data are restricted; these daily tiles are what NOAA publishes.
* **Satellite:** GOES GLM L2 LCFA flashes from the public NODD buckets
  (``noaa-goes19`` and the others), every 20-second file of the day, good
  quality flashes only (``flash_quality_flag == 0``).  Each flash is placed
  in the same 0.1 degree tile by its centroid and counted on the UTC day of
  its first event.
* **The fit:** tiles are summed into ``block_deg`` blocks (default 1 degree)
  so that GLM's parallax and navigation offsets of a few km do not decide
  which tile a flash lands in.  Blocks inside the bounding box with at least
  ``min_glm`` GLM flashes in the day are kept, whether NLDN saw anything or
  not (no ground strikes where GLM saw lightning is information).  The
  default box (105-75 W, 25-45 N) also takes in northern Mexico, the Gulf and
  Atlantic coasts and southern Canada, where NLDN's detection falls off; in
  the 2026 fit every kept block had NLDN lightning, so none of them read as
  zero.  The scale
  is the pooled ratio sum(NLDN) / sum(GLM) over the kept block-days; the
  per-day pooled ratios and the block ratios' quartiles are its spread.

What the number means, and what it does not
-------------------------------------------
* It converts GLM flashes into the units NCEI's tiles count.  NCEI calls them
  "strikes" and does not say whether they are flashes or strokes.  A CG
  flash has 2-3 strokes on average, so if the tiles count flashes, GSI's
  stroke table would need about twice the scale.  The receipt says so.
* It is an average over the cases' storms, days and nights.  GLM's detection
  efficiency varies with the time of day, the view angle and the storm
  (dense cloud above the channel hides optical emission), and the ratio of
  intra-cloud to CG lightning varies with the storm regime.  The spread over
  cases is the realistic uncertainty, not a standard error.
* The GSI table was tuned on 13 km RAP cells over 20 minutes; a daily ratio
  carries over to a 20-minute count only if the ratio does not depend on the
  flash rate.  That is assumed, not measured.
* MTG LI has no public ground network in its field of view with counts like
  these, so it has no fitted value (:func:`resolve_stroke_scale` refuses it
  by name).  A GLM/LI cross-calibration over their overlap (the Atlantic and
  eastern South America), chained to this GLM fit, is the natural next step.

The fitted values live in :data:`STROKE_SCALES`.  Nothing reads them by
default: the GSI adapter's ``--scale`` stays 1 unless ``--scale-from glm``
is given, and WRFDA's lightning lane (flash rates, not strokes) never uses
them.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import io
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

NLDN_TILES_URL = "https://www.ncei.noaa.gov/pub/data/swdi/database-csv/v2/nldn-tiles-{month}.csv.gz"
GLM_BUCKET = "https://noaa-goes{satellite}.s3.amazonaws.com"
GLM_PREFIX = "GLM-L2-LCFA/{year:04d}/{doy:03d}/{hour:02d}/"
_USER_AGENT = "woof-lightning-calibration"
_HDF5_LOCK = threading.Lock()


@dataclass(frozen=True)
class StrokeScale:
    """A fitted flash-to-stroke scale for one flash product."""

    product: str
    value: float
    target: str
    method: str
    cases: tuple[str, ...]
    per_case: tuple[float, ...]
    bbox: tuple[float, float, float, float]
    notes: str = ""


#: Fitted scales by flash product key (the keys :mod:`woof.obs.lightning` uses).
#: The GLM entry is the pooled ratio of the cases listed; see the module docstring
#: and docs/lightning-da.md "Calibrating the flash-to-stroke scale".
STROKE_SCALES: dict[str, StrokeScale] = {
    # fit-glm, GOES-19, 2026-12-11: 1119 block-days, 2,816,856 GLM flashes, 776,212 NLDN strikes;
    # block ratio quartiles 0.152 / 0.236 / 0.378
    "glm": StrokeScale(
        product="glm", value=0.2756, target="NCEI SWDI nldn-tiles (Vaisala NLDN strikes per 0.1 deg per UTC day)",
        method="pooled sum(NLDN)/sum(GLM) over 1-degree block-days with >= 50 good GLM flashes, "
               "GOES-19 LCFA, 105-75W 25-45N",
        cases=("2026-06-19", "2026-06-23", "2026-07-05", "2026-07-18"),
        per_case=(0.2763, 0.3098, 0.2360, 0.3054),
        bbox=(-105.0, 25.0, -75.0, 45.0),
        notes="NCEI's tiles count 'strikes' (flashes or strokes not stated); about 2x if they are CG flashes"),
}


#: Products with no fitted scale, and why.
UNCALIBRATED = {
    "mtg-li-lfl": "MTG LI has no public ground-network counts in its field of view to fit against; "
                  "cross-calibrate it to GLM over their overlap first",
}


def resolve_stroke_scale(product: str) -> StrokeScale:
    """The fitted scale for ``product``, or a refusal that names what is known."""

    if product in STROKE_SCALES:
        return STROKE_SCALES[product]
    reason = UNCALIBRATED.get(product, "no calibration has been fitted for it")
    raise ValueError(f"no flash-to-stroke scale for {product!r}: {reason} "
                     f"(fitted: {sorted(STROKE_SCALES) or 'none'}); give --scale explicitly")


# --------------------------------------------------------------------------- tiles

def tile_index(value) -> np.ndarray:
    """NCEI's 0.1 degree tile of a coordinate, as an integer in tenths of a degree.

    The nearest tenth, halves away from zero: SWDI's example puts -95.45 in the
    tile from -95.4500 to -95.5499 (centre -95.5) and 36.88 in 36.85-36.9499.
    """

    tenths = np.asarray(value, dtype=np.float64) * 10.0
    return (np.sign(tenths) * np.floor(np.abs(tenths) + 0.5)).astype(np.int64)


@dataclass
class TileCounts:
    """Counts per (UTC day, tile): ``day`` as ``YYYYMMDD`` ints, ``lon``/``lat`` in tenths of a degree."""

    day: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    count: np.ndarray
    sources: list = field(default_factory=list)

    def select(self, mask) -> "TileCounts":
        return TileCounts(self.day[mask], self.lon[mask], self.lat[mask], self.count[mask], list(self.sources))

    def total(self) -> float:
        return float(self.count.sum())


def read_nldn_tiles(path, *, days: Iterable[int] | None = None) -> TileCounts:
    """One NCEI ``nldn-tiles`` CSV (``.csv`` or ``.csv.gz``): ``ZDAY,CENTERLON,CENTERLAT,TOTAL_COUNT``."""

    path = Path(path)
    raw = path.read_bytes()
    text = gzip.decompress(raw).decode() if raw[:2] == b"\x1f\x8b" else raw.decode()
    header, rows = None, []
    wanted = None if days is None else {int(d) for d in days}
    for line in text.splitlines():
        if line.startswith("#"):
            fields = line.lstrip("#").strip().split(",")
            if fields[:1] == ["ZDAY"]:
                header = fields
            continue
        if not line.strip():
            continue
        if header != ["ZDAY", "CENTERLON", "CENTERLAT", "TOTAL_COUNT"]:
            raise ValueError(f"{path.name}: expected the header ZDAY,CENTERLON,CENTERLAT,TOTAL_COUNT, got {header}")
        day, lon, lat, count = line.split(",")
        if wanted is not None and int(day) not in wanted:
            continue
        rows.append((int(day), float(lon), float(lat), float(count)))
    if header is None:
        raise ValueError(f"{path.name}: not an NCEI nldn-tiles file (no #ZDAY header)")
    a = np.array(rows, dtype=np.float64).reshape(-1, 4)
    return TileCounts(a[:, 0].astype(np.int64), tile_index(a[:, 1]), tile_index(a[:, 2]), a[:, 3], [str(path)])


def count_tiles(lat, lon, when: np.ndarray, *, sources=()) -> TileCounts:
    """Points (degrees; ``when`` datetime64) counted per UTC day and 0.1 degree tile."""

    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    days = np.asarray(when).astype("datetime64[D]")
    ymd = np.array([int(str(d).replace("-", "")) for d in days.tolist()], dtype=np.int64) if days.size else \
        np.zeros(0, np.int64)
    keys = np.stack([ymd, tile_index(lon), tile_index(lat)], axis=1) if ymd.size else np.zeros((0, 3), np.int64)
    unique, counts = np.unique(keys, axis=0, return_counts=True)
    return TileCounts(unique[:, 0], unique[:, 1], unique[:, 2], counts.astype(np.float64), list(sources))


def merge_counts(parts: Iterable[TileCounts]) -> TileCounts:
    """Sum counts of the same (day, tile) across parts."""

    parts = [p for p in parts if p.count.size]
    sources = [s for p in parts for s in p.sources]
    if not parts:
        return TileCounts(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), sources)
    keys = np.concatenate([np.stack([p.day, p.lon, p.lat], axis=1) for p in parts])
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    total = np.zeros(len(unique))
    np.add.at(total, inverse.ravel(), np.concatenate([p.count for p in parts]))
    return TileCounts(unique[:, 0], unique[:, 1], unique[:, 2], total, sources)


# --------------------------------------------------------------------------- the fit

def _blocks(counts: TileCounts, block_deg: float, bbox) -> dict:
    west, south, east, north = bbox
    lon, lat = counts.lon / 10.0, counts.lat / 10.0
    inside = (lon >= west) & (lon < east) & (lat >= south) & (lat < north)
    size = float(block_deg)
    bx = np.floor((lon[inside] - west) / size).astype(np.int64)
    by = np.floor((lat[inside] - south) / size).astype(np.int64)
    out: dict = {}
    for d, i, j, c in zip(counts.day[inside].tolist(), bx.tolist(), by.tolist(), counts.count[inside].tolist()):
        out[(d, i, j)] = out.get((d, i, j), 0.0) + c
    return out


def fit_scale(satellite: TileCounts, ground: TileCounts, *, bbox, block_deg: float = 1.0,
              min_glm: float = 50.0) -> dict:
    """The pooled ground/satellite ratio over ``block_deg`` blocks with at least ``min_glm`` satellite flashes.

    ``bbox`` is ``(west, south, east, north)``.  Days present in only one of the inputs are refused:
    a missing day would read as zero lightning.
    """

    sat_days, ground_days = set(satellite.day.tolist()), set(ground.day.tolist())
    if sat_days != ground_days:
        raise ValueError(f"the inputs cover different days: satellite {sorted(sat_days)}, "
                         f"ground {sorted(ground_days)}")
    s, g = _blocks(satellite, block_deg, bbox), _blocks(ground, block_deg, bbox)
    kept = sorted(k for k, v in s.items() if v >= min_glm)
    if not kept:
        raise ValueError(f"no {block_deg} degree block has {min_glm} or more satellite flashes in {bbox}")
    sat = np.array([s[k] for k in kept])
    gnd = np.array([g.get(k, 0.0) for k in kept])
    ratio = gnd / sat
    per_day = {}
    for d in sorted({k[0] for k in kept}):
        pick = np.array([k[0] == d for k in kept])
        per_day[str(d)] = {"scale": float(gnd[pick].sum() / sat[pick].sum()), "blocks": int(pick.sum()),
                           "satellite_flashes": float(sat[pick].sum()), "ground_count": float(gnd[pick].sum())}
    q25, q50, q75 = np.percentile(ratio, [25, 50, 75])
    return {
        "scale": float(gnd.sum() / sat.sum()),
        "per_day": per_day,
        "block_ratio_quartiles": [float(q25), float(q50), float(q75)],
        "blocks": len(kept),
        "blocks_without_ground": int((gnd == 0).sum()),
        "satellite_flashes": float(sat.sum()),
        "ground_count": float(gnd.sum()),
        "bbox": [float(v) for v in bbox],
        "block_deg": float(block_deg),
        "min_glm": float(min_glm),
    }


# --------------------------------------------------------------------------- GLM

def read_glm_lcfa(data: bytes | str | Path, *, name: str = "glm.nc"):
    """Good-quality flashes of one GLM L2 LCFA file: ``(lat, lon, time datetime64[ms])``."""

    import netCDF4  # noqa: PLC0415

    if isinstance(data, (str, Path)):
        name, data = str(data), Path(data).read_bytes()
    with netCDF4.Dataset(name, memory=data) as ds:
        if "flash_lat" not in ds.variables:
            raise ValueError(f"{name}: not a GLM LCFA file (no flash_lat)")
        lat = np.ma.filled(ds["flash_lat"][:].astype(np.float64), np.nan)
        lon = np.ma.filled(ds["flash_lon"][:].astype(np.float64), np.nan)
        quality = np.ma.filled(ds["flash_quality_flag"][:], -1)
        offset = np.ma.filled(ds["flash_time_offset_of_first_event"][:].astype(np.float64), np.nan)
        units = ds["flash_time_offset_of_first_event"].units
    match = re.match(r"seconds since (\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d(?:\.\d+)?)", units)
    if match is None:
        raise ValueError(f"{name}: flash time units {units!r}")
    base = np.datetime64(f"{match.group(1)}T{match.group(2)}", "ms")
    ok = (quality == 0) & np.isfinite(lat) & np.isfinite(lon) & np.isfinite(offset)
    when = base + np.round(offset[ok] * 1000.0).astype("timedelta64[ms]")
    return lat[ok], lon[ok], when


def _get(url: str, *, attempts: int = 4) -> bytes:
    last = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise OSError(f"{url}: not found") from error
            last = error
        except (OSError, http.client.HTTPException) as error:  # URLError, timeouts, short reads
            last = error
        time.sleep(2.0 ** attempt)
    raise OSError(f"{url}: {last}")


def glm_keys(satellite: int, day: date) -> list[str]:
    """Every LCFA object of ``day`` (its 24 hour prefixes) in the NODD bucket."""

    bucket = GLM_BUCKET.format(satellite=satellite)
    doy = day.timetuple().tm_yday
    keys = []
    for hour in range(24):
        prefix = GLM_PREFIX.format(year=day.year, doy=doy, hour=hour)
        token = None
        while True:
            query = {"list-type": "2", "prefix": prefix}
            if token:
                query["continuation-token"] = token
            text = _get(f"{bucket}/?{urllib.parse.urlencode(query)}").decode()
            keys += re.findall(r"<Key>([^<]+\.nc)</Key>", text)
            more = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
            if not more:
                break
            token = more.group(1)
    return keys


_GLM_START = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})\d_")


def check_glm_coverage(keys, day: date, *, max_gap_seconds: float = 60.0) -> None:
    """Refuse a day whose LCFA files (20 s each) leave a gap over ``max_gap_seconds``.

    The ground side is a whole day, so any missing GLM time would bias the scale up.
    Gaps are measured between consecutive file start times, and from midnight to the
    first file and from the last file's end to the next midnight.
    """

    starts = []
    for key in keys:
        m = _GLM_START.search(key)
        if m is None:
            raise ValueError(f"{key}: no _sYYYYJJJHHMMSS start time in the name")
        year, doy, hh, mm, ss = (int(g) for g in m.groups())
        starts.append(datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh,
                                                                             minutes=mm, seconds=ss))
    midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    edges = [midnight - timedelta(seconds=20)] + sorted(starts) + [midnight + timedelta(days=1)]
    gaps = [(b - a).total_seconds() - 20.0 for a, b in zip(edges, edges[1:])]
    worst = max(gaps)
    if worst > max_gap_seconds:
        at = edges[gaps.index(worst)]
        raise ValueError(f"GLM {day}: {len(keys)} LCFA files leave a {worst:.0f} s gap after "
                         f"{at:%H:%M:%S}; a gap would read as missing lightning")


def glm_day_counts(satellite: int, day: date, *, workers: int = 8, progress=None) -> TileCounts:
    """GLM flashes of one UTC day per 0.1 degree tile, streamed (no file is kept)."""

    bucket = GLM_BUCKET.format(satellite=satellite)
    keys = glm_keys(satellite, day)
    check_glm_coverage(keys, day)

    def one(key):
        data = _get(f"{bucket}/{key}")
        with _HDF5_LOCK:   # the HDF5 library is not thread-safe; only the downloads run in parallel
            lat, lon, when = read_glm_lcfa(data, name=key)
        return count_tiles(lat, lon, when)

    parts = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, part in enumerate(pool.map(one, keys), 1):
            parts.append(part)
            if progress and n % 500 == 0:
                progress(f"{day} {n}/{len(keys)}")
    merged = merge_counts(parts)
    ymd = int(day.strftime("%Y%m%d"))
    merged = merged.select(merged.day == ymd)   # the first and last files straddle midnight
    merged.sources = [f"{bucket}/{GLM_PREFIX.format(year=day.year, doy=day.timetuple().tm_yday, hour=0)[:-3]}"
                      f" ({len(keys)} LCFA files)"]
    return merged


# --------------------------------------------------------------------------- command line

def _fit_glm(args) -> int:
    days = [date.fromisoformat(d) for d in args.day]
    months = sorted({d.strftime("%Y%m") for d in days})
    ground_parts, satellite_parts = [], []
    for month in months:
        path = Path(args.nldn_dir) / f"nldn-tiles-{month}.csv.gz"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".part")
            tmp.write_bytes(_get(NLDN_TILES_URL.format(month=month)))
            tmp.replace(path)
        ground_parts.append(read_nldn_tiles(path, days=[int(d.strftime("%Y%m%d")) for d in days]))
    for day in days:
        cache = Path(args.nldn_dir) / f"glm-g{args.satellite}-{day:%Y%m%d}.tiles.npz"
        if cache.is_file():
            z = np.load(cache)
            part = TileCounts(z["day"], z["lon"], z["lat"], z["count"], [str(cache)])
        else:
            part = glm_day_counts(args.satellite, day, workers=args.workers,
                                  progress=lambda m: print(m, file=sys.stderr, flush=True))
            tmp = cache.with_name(cache.name + ".part.npz")
            np.savez(tmp, day=part.day, lon=part.lon, lat=part.lat, count=part.count)
            tmp.replace(cache)
        satellite_parts.append(part)
    ground, satellite = merge_counts(ground_parts), merge_counts(satellite_parts)
    result = fit_scale(satellite, ground, bbox=args.bbox, block_deg=args.block_deg, min_glm=args.min_glm)
    result.update(product="glm", satellite=f"GOES-{args.satellite}", days=[d.isoformat() for d in days],
                  ground="NCEI SWDI nldn-tiles (Vaisala NLDN strikes per 0.1 degree tile per UTC day)")
    print(json.dumps(result, indent=2))
    return 0


def _bbox(text: str):
    values = [float(v) for v in text.split(",")]
    if len(values) != 4 or not (values[0] < values[2] and values[1] < values[3]):
        raise argparse.ArgumentTypeError("west,south,east,north")
    return tuple(values)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m woof.obs.lightning_calibration",
                                description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit-glm", help="fit GLM's flash-to-NLDN scale over whole UTC days")
    fit.add_argument("--day", action="append", required=True, help="UTC day, YYYY-MM-DD (repeat)")
    fit.add_argument("--satellite", type=int, default=19, help="GOES number of the GLM (default 19, GOES-East)")
    fit.add_argument("--bbox", type=_bbox, default=(-105.0, 25.0, -75.0, 45.0),
                     help="west,south,east,north (default: the central and eastern US, near GOES-East nadir)")
    fit.add_argument("--block-deg", type=float, default=1.0)
    fit.add_argument("--min-glm", type=float, default=50.0)
    fit.add_argument("--nldn-dir", required=True, help="cache for the NCEI monthly tile files and GLM day tiles")
    fit.add_argument("--workers", type=int, default=8)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _fit_glm(args)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"lightning_calibration: {error}", file=sys.stderr)
        return 2


__all__ = ["STROKE_SCALES", "StrokeScale", "TileCounts", "UNCALIBRATED", "count_tiles", "fit_scale",
           "check_glm_coverage", "glm_day_counts", "merge_counts", "read_glm_lcfa", "read_nldn_tiles", "resolve_stroke_scale",
           "tile_index"]

if __name__ == "__main__":
    raise SystemExit(main())
