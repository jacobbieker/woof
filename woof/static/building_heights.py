"""The default building-height chain of ``woof buildings``, and its licence gate.

By default (``heights="auto"``) building heights come only from sources
that are not ODbL, in this order, each one filling only the pixels the
sources before it left unknown:

1. national lidar, where a national programme publishes a surface and a
   terrain model that can be read without registration:

   * Scotland: the Scottish Public Sector LiDAR phases 1-6 (Open
     Government Licence v3.0; AWS Open Data bucket ``srsp-open-data``),
     newest phase first;
   * England: the Environment Agency LIDAR Composite 1 m last-return DSM
     and DTM (Open Government Licence v3.0; the EA's public WCS);

   heights are ``DSM - DTM`` on a British National Grid lattice, filtered
   by :func:`woof.static.buildings.ndsm_heights`;
2. Google: the GEM-15 v1 surface minus terrain model (CC BY 4.0), where
   GEM-15 publishes and its producer does not exclude or offset the area;
3. GHSL: GHS-BUILT-H R2023A net building height (2018) with GHS-BUILT-S
   R2023A built surface (2020), 100 m, CC BY 4.0 (AWS Open Data bucket
   ``jrc-ghsl``), the global fallback.  Each 100 m cell's built surface is
   laid out as one centred block of 10 m sub-pixels at the cell's net
   building height, so plan area and mean height are GHSL's; walls and
   frontal areas are those of that one block, a coarse stand-in.

User-supplied surface and terrain models (``ndsm=[(dsm, dtm, source)]``,
for example products of the USGS 3DEP point clouds, public domain) come
before all of these.  3DBAG (the Netherlands, CC BY 4.0) is read on
request (``heights="3dbag"``): it gives footprints with heights, not a
raster, and its coverage stops at the Dutch border.  Google Open Buildings
v3 polygons and 2.5D Temporal heights (CC BY 4.0) cover Africa, South and
South-East Asia, Latin America and the Caribbean only, and woof does not
fetch them yet: give v3 polygons as a footprint file
(``PATH:google-open-buildings``).

Overture, Microsoft and OpenStreetMap footprints are ODbL 1.0.  They are
never read unless the caller opts in (``allow_odbl``), which
:func:`require_odbl_opt_in` checks; the product then carries their
attribution, and a derived database shared publicly must itself be ODbL.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from woof.static.buildings import (BUILDING_SOURCES, ODBL_SOURCES,
                                   HeightRaster, ndsm_heights)

#: ``heights`` choices.  ``auto`` is the chain above; the others take one
#: tier alone; ``none`` reads no heights (footprint attributes only).
HEIGHT_CHOICES = ("auto", "scotland-lidar", "ea-lidar", "gem15", "ghsl",
                  "3dbag", "none")

#: Rough lon/lat boxes (west, south, east, north) inside which a national
#: tier is tried at all; the data decide the exact coverage (pixels the
#: programme does not publish stay unknown for the next tier).
SCOTLAND_BOX = (-8.8, 54.5, -0.6, 61.0)
ENGLAND_BOX = (-6.5, 49.8, 2.0, 55.9)
NETHERLANDS_BOX = (3.2, 50.7, 7.3, 53.7)

#: The British National Grid the national lidar of Great Britain is on.
BNG = "EPSG:27700"
#: Finest lidar lattice: both programmes publish 0.5-1 m; 1 m is enough
#: for the model grids the product serves and keeps fetches small.
LIDAR_MIN_RESOLUTION_M = 1.0

SRSP_BASE = "https://srsp-open-data.s3.eu-west-2.amazonaws.com"
#: Newest first: where phases overlap the newer survey wins.
SRSP_PHASES = ("phase-6", "phase-5", "phase-4", "phase-3", "phase-2",
               "phase-1")
_SRSP_TILE = re.compile(
    r"(?P<sq>[A-Z]{2}\d{2})(?P<q>NE|NW|SE|SW)?_\d+(?:CM|M)_"
    r"(?P<kind>DSM|DTM)_PHASE\d\.tif$", re.IGNORECASE)

EA_WCS = "https://environment.data.gov.uk/spatialdata/{service}/wcs"
EA_COVERAGES = {
    "dsm": ("lidar-composite-digital-surface-model-last-return-dsm-1m",
            "9ba4d5ac-d596-445a-9056-dae3ddec0178__"
            "Lidar_Composite_Elevation_LZ_DSM_1m"),
    "dtm": ("lidar-composite-digital-terrain-model-dtm-1m",
            "13787b9a-26a4-4775-8523-806d13af58fc__"
            "Lidar_Composite_Elevation_DTM_1m"),
}
#: Largest WCS request, pixels per side.
EA_CHUNK_PX = 2000

GHSL_BASE = "https://jrc-ghsl.s3.eu-central-1.amazonaws.com"
GHSL_HEIGHT_KEY = ("ghs-built-h-anbh/r2023a/54009/100m/2018/"
                   "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0.tif")
GHSL_SURFACE_KEY = ("ghs-built-s/r2023a/54009/100m/2020/"
                    "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0.tif")
GHSL_CRS = "ESRI:54009"
GHSL_CELL_M = 100.0
GHSL_SUB = 10

DBAG_WFS = "https://data.3dbag.nl/api/BAG3D/wfs"
DBAG_PAGE = 1000


class HeightSourceRefusal(ValueError):
    """A height source cannot be read (offline and not cached, or a
    request the source refuses)."""


class OdblRefusal(ValueError):
    """An ODbL source was asked for without the explicit opt-in."""


def odbl_attributions(sources) -> list[str]:
    return [BUILDING_SOURCES[s]["attribution"]
            for s in sorted(set(sources) & ODBL_SOURCES)]


def require_odbl_opt_in(sources, allow_odbl: bool) -> list[str]:
    """Refuse ODbL ``sources`` unless ``allow_odbl``; return the ODbL
    attribution lines the product will carry."""
    odbl = sorted(set(sources) & ODBL_SOURCES)
    if odbl and not allow_odbl:
        raise OdblRefusal(
            f"{', '.join(odbl)} footprints are ODbL 1.0, which woof reads "
            "only on an explicit opt-in: pass --allow-odbl (allow_odbl="
            "True).  The product then carries the attribution ("
            + "; ".join(odbl_attributions(odbl)) + ") and any database "
            "derived from it that is shared publicly must itself be ODbL.  "
            "The default heights (national lidar, GEM-15, GHSL) need no "
            "opt-in.")
    return odbl_attributions(odbl)


def _meets(bbox, box) -> bool:
    w, s, e, n = box
    return not (bbox.lon_max < w or bbox.lon_min > e or bbox.lat_max < s
                or bbox.lat_min > n)


def _inside(bbox, box) -> bool:
    w, s, e, n = box
    return (bbox.lon_min >= w and bbox.lon_max <= e and bbox.lat_min >= s
            and bbox.lat_max <= n)


# --------------------------------------------------------------------------
# Lattices and the cache
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Lattice:
    """A north-up pixel lattice: (x0, y0) is the top-left corner."""

    crs: str
    x0: float
    y0: float
    res: float
    cols: int
    rows: int

    def bounds(self):
        return (self.x0, self.y0 - self.rows * self.res,
                self.x0 + self.cols * self.res, self.y0)

    def raster(self, height, sources) -> HeightRaster:
        return HeightRaster(np.asarray(height, np.float32), self.x0, self.y0,
                            self.res, self.res, self.crs, tuple(sources))


def lattice_over(bbox, crs: str, res: float, *, max_pixels: int) -> Lattice:
    """The ``res`` lattice of ``crs`` (pixel edges on multiples of
    ``res``) covering the lon/lat ``bbox``; over ``max_pixels`` refuses."""
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xmin, ymin, xmax, ymax = tr.transform_bounds(
        bbox.lon_min, bbox.lat_min, bbox.lon_max, bbox.lat_max,
        densify_pts=64)
    x0 = math.floor(xmin / res) * res
    y1 = math.floor(ymin / res) * res
    cols = int(math.ceil(xmax / res)) - int(math.floor(xmin / res))
    rows = int(math.ceil(ymax / res)) - int(math.floor(ymin / res))
    if cols * rows > max_pixels:
        raise ValueError(
            f"a {res:g} m lidar lattice over this domain has "
            f"{cols * rows:,} pixels (most {max_pixels:,}); pass a coarser "
            "--resolution or build the product for a smaller domain")
    return Lattice(crs, float(x0), float(y1 + rows * res), float(res),
                   cols, rows)


def _cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()
                          ).hexdigest()[:32]


def _cached_arrays(folder: Path, key: str, offline: bool, make, what: str):
    """Arrays (and a JSON receipt) cached as ``folder/key.npz``; ``make``
    builds them; offline refuses when they are not cached."""
    path = Path(folder) / f"{key}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "receipt"}
            receipt = json.loads(str(z["receipt"]))
        receipt["cached"] = True
        return arrays, receipt
    if offline:
        raise HeightSourceRefusal(
            f"{what} is not in the cache ({path}) and --offline forbids "
            "fetching it")
    arrays, receipt = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part.npz")
    np.savez_compressed(tmp, receipt=np.array(json.dumps(receipt)),
                        **arrays)
    tmp.replace(path)
    return arrays, dict(receipt, cached=False)


def _read_into(url: str, lattice: Lattice, out: np.ndarray, *,
               resampling="nearest") -> int:
    """Read the part of a north-up raster under ``lattice`` into ``out``
    (NaN outside it or where it has no data).  Returns pixels read."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    with rasterio.open(url) as src:
        if src.transform.b or src.transform.d:
            raise HeightSourceRefusal(f"{url}: rotated rasters are not read")
        L, B, R, T = src.bounds
        lx0, ly0, lx1, ly1 = lattice.bounds()
        x0, x1 = max(L, lx0), min(R, lx1)
        y0, y1 = max(B, ly0), min(T, ly1)
        c0 = int(math.floor((x0 - lattice.x0) / lattice.res + 1e-9))
        c1 = int(math.ceil((x1 - lattice.x0) / lattice.res - 1e-9))
        r0 = int(math.floor((lattice.y0 - y1) / lattice.res + 1e-9))
        r1 = int(math.ceil((lattice.y0 - y0) / lattice.res - 1e-9))
        if c1 <= c0 or r1 <= r0:
            return 0
        window = from_bounds(lattice.x0 + c0 * lattice.res,
                             lattice.y0 - r1 * lattice.res,
                             lattice.x0 + c1 * lattice.res,
                             lattice.y0 - r0 * lattice.res, src.transform)
        data = src.read(1, window=window, out_shape=(r1 - r0, c1 - c0),
                        resampling=getattr(Resampling, resampling),
                        boundless=True, fill_value=src.nodata
                        if src.nodata is not None else np.nan,
                        masked=True)
        block = np.asarray(data.astype(np.float32).filled(np.nan),
                           np.float32)
        block[~np.isfinite(block)] = np.nan
        out[r0:r1, c0:c1] = block
        return int(np.isfinite(block).sum())


# --------------------------------------------------------------------------
# Scotland: Scottish Public Sector LiDAR
# --------------------------------------------------------------------------

def os_square(easting: float, northing: float) -> str:
    """The OS National Grid 10 km square (e.g. ``NT27``) holding a point."""
    e100, n100 = int(easting // 100_000), int(northing // 100_000)
    if not (0 <= e100 < 7 and 0 <= n100 < 13):
        raise ValueError(f"({easting}, {northing}) is off the National Grid")
    l1 = (19 - n100) - (19 - n100) % 5 + (e100 + 10) // 5
    l2 = (19 - n100) * 5 % 25 + e100 % 5
    l1 += l1 > 7     # the grid letters skip I
    l2 += l2 > 7
    return (chr(ord("A") + l1) + chr(ord("A") + l2)
            + f"{int(easting % 100_000) // 10_000}"
            f"{int(northing % 100_000) // 10_000}")


def square_origin(square: str) -> tuple[float, float]:
    """South-west corner (easting, northing) of a 10 km square name."""
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    l1, l2 = letters.index(square[0]), letters.index(square[1])
    e = ((l1 - 2) % 5) * 5 + l2 % 5
    n = (19 - (l1 // 5) * 5) - l2 // 5
    return (e * 100_000 + int(square[2]) * 10_000,
            n * 100_000 + int(square[3]) * 10_000)


def _tile_bounds(square: str, quarter: str | None):
    e, n = square_origin(square)
    if not quarter:
        return (e, n, e + 10_000, n + 10_000)
    e += 5_000 if quarter[1] == "E" else 0
    n += 5_000 if quarter[0] == "N" else 0
    return (e, n, e + 5_000, n + 5_000)


def _s3_keys(base: str, prefix: str, urlopen=None) -> list[str]:
    """Every key under ``prefix`` of an anonymous S3 bucket."""
    opener = urlopen or (lambda url: urllib.request.urlopen(url, timeout=60))
    keys, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        with opener(f"{base}/?{urllib.parse.urlencode(query)}") as resp:
            text = resp.read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", text)
        more = re.search(r"<NextContinuationToken>([^<]+)<", text)
        if not more:
            return keys
        token = more.group(1)


def srsp_tile_pairs(lattice: Lattice, *, list_keys=None):
    """``(phase, tile, bounds, dsm_url, dtm_url)`` of every Scottish lidar
    tile under ``lattice`` (a BNG lattice) with both models, newest phase
    first."""
    list_keys = list_keys or (lambda prefix: _s3_keys(SRSP_BASE, prefix))
    x0, y0, x1, y1 = lattice.bounds()
    squares = sorted({os_square(e, n)
                      for e in np.arange(math.floor(x0 / 1e4) * 1e4, x1, 1e4)
                      for n in np.arange(math.floor(y0 / 1e4) * 1e4, y1, 1e4)
                      if 0 <= e < 700_000 and 0 <= n < 1_300_000})
    pairs = []
    for phase in SRSP_PHASES:
        for square in squares:
            found = {}
            for kind in ("dsm", "dtm"):
                for key in list_keys(f"lidar/{phase}/{kind}/27700/gridded/"
                                     f"{square}"):
                    m = _SRSP_TILE.search(key)
                    if m and m["kind"].lower() == kind:
                        found.setdefault((m["sq"].upper(), (m["q"] or "")
                                          .upper()), {})[kind] = key
            for (sq, q), kinds in sorted(found.items()):
                if len(kinds) != 2:
                    continue
                b = _tile_bounds(sq, q or None)
                if b[2] <= x0 or b[0] >= x1 or b[3] <= y0 or b[1] >= y1:
                    continue
                pairs.append((phase, sq + q, b,
                              f"{SRSP_BASE}/{kinds['dsm']}",
                              f"{SRSP_BASE}/{kinds['dtm']}"))
    return pairs


def fetch_scotland_lidar(lattice: Lattice, cache_root: Path, *,
                         offline: bool = False, list_keys=None,
                         read_into=None):
    """Scottish lidar DSM and DTM on ``lattice`` (NaN where unpublished),
    newest phase first, each pixel from one survey's pair."""
    read_into = read_into or (lambda url, lat, out: _read_into(
        "/vsicurl/" + url, lat, out))

    def make():
        pairs = srsp_tile_pairs(lattice, list_keys=list_keys)
        dsm = np.full((lattice.rows, lattice.cols), np.nan, np.float32)
        dtm = dsm.copy()
        used = []
        for phase, tile, _, dsm_url, dtm_url in pairs:
            a = np.full_like(dsm, np.nan)
            b = np.full_like(dsm, np.nan)
            read_into(dsm_url, lattice, a)
            read_into(dtm_url, lattice, b)
            take = np.isnan(dsm) & np.isfinite(a) & np.isfinite(b)
            if take.any():
                dsm[take], dtm[take] = a[take], b[take]
                used.append(dict(phase=phase, tile=tile,
                                 pixels=int(take.sum())))
        return dict(dsm=dsm, dtm=dtm), dict(source="scotland-lidar",
                                            tiles=used)

    return _cached_arrays(Path(cache_root) / "scotland-lidar",
                          _cache_key("scotland-lidar", lattice.crs,
                                     lattice.bounds(), lattice.res),
                          offline, make, "Scottish lidar over this domain")


# --------------------------------------------------------------------------
# England: Environment Agency LIDAR Composite (WCS)
# --------------------------------------------------------------------------

def _ea_request(kind: str, bounds, res: float) -> str:
    service, coverage = EA_COVERAGES[kind]
    x0, y0, x1, y1 = bounds
    query = [("service", "WCS"), ("version", "2.0.1"),
             ("request", "GetCoverage"), ("CoverageId", coverage),
             ("format", "image/tiff"), ("subset", f"E({x0:.3f},{x1:.3f})"),
             ("subset", f"N({y0:.3f},{y1:.3f})")]
    if res > 1.0:
        query.append(("SCALEFACTOR", f"{1.0 / res:.9g}"))
    return (EA_WCS.format(service=service) + "?"
            + urllib.parse.urlencode(query, safe="(),"))


def fetch_ea_lidar(lattice: Lattice, cache_root: Path, *,
                   offline: bool = False, urlopen=None):
    """EA LIDAR Composite last-return DSM and DTM on ``lattice`` (NaN
    outside England and where unsurveyed), in WCS chunks."""
    opener = urlopen or (lambda url: urllib.request.urlopen(url, timeout=120))

    def make():
        from rasterio.io import MemoryFile
        arrays = {}
        for kind in ("dsm", "dtm"):
            full = np.full((lattice.rows, lattice.cols), np.nan, np.float32)
            for r0 in range(0, lattice.rows, EA_CHUNK_PX):
                for c0 in range(0, lattice.cols, EA_CHUNK_PX):
                    r1 = min(lattice.rows, r0 + EA_CHUNK_PX)
                    c1 = min(lattice.cols, c0 + EA_CHUNK_PX)
                    sub = Lattice(lattice.crs, lattice.x0 + c0 * lattice.res,
                                  lattice.y0 - r0 * lattice.res, lattice.res,
                                  c1 - c0, r1 - r0)
                    with opener(_ea_request(kind, sub.bounds(),
                                            lattice.res)) as resp:
                        body = resp.read()
                    if not body.startswith((b"II*\x00", b"MM\x00*")):
                        raise HeightSourceRefusal(
                            "the Environment Agency WCS did not return a "
                            f"GeoTIFF: {body[:200]!r}")
                    block = np.full((sub.rows, sub.cols), np.nan, np.float32)
                    with MemoryFile(body) as mem:
                        _read_into(mem.name, sub, block)
                    full[r0:r1, c0:c1] = block
            arrays[kind] = full
        return arrays, dict(source="ea-lidar", coverages={
            k: v[1] for k, v in EA_COVERAGES.items()})

    return _cached_arrays(Path(cache_root) / "ea-lidar",
                          _cache_key("ea-lidar", lattice.crs,
                                     lattice.bounds(), lattice.res),
                          offline, make, "EA lidar over this domain")


# --------------------------------------------------------------------------
# GHSL BUILT-H / BUILT-S
# --------------------------------------------------------------------------

def _block_rank(n: int = GHSL_SUB) -> np.ndarray:
    """Fill order of a cell's n x n sub-pixels: a centred block that
    grows ring by ring (Chebyshev distance from the centre, then row)."""
    c = (n - 1) / 2.0
    i, j = np.mgrid[0:n, 0:n]
    d = np.maximum(np.abs(i - c), np.abs(j - c))
    order = np.lexsort((j.ravel(), i.ravel(), d.ravel()))
    rank = np.empty(n * n, np.int64)
    rank[order] = np.arange(n * n)
    return rank.reshape(n, n)


def ghsl_height_raster(height, surface, x0: float, y0: float,
                       sub: int = GHSL_SUB) -> HeightRaster:
    """GHSL 100 m cells (net building height in m, built surface in m2)
    as a ``sub`` x ``sub`` sub-pixel height raster: each cell's built
    surface becomes one centred block at its height; a cell with either
    value missing is unknown (NaN); built surface without a height is
    left unbuilt."""
    height = np.asarray(height, np.float64)
    surface = np.asarray(surface, np.float64)
    unknown = ~(np.isfinite(height) & np.isfinite(surface))
    pixel_m2 = (GHSL_CELL_M / sub) ** 2
    k = np.where(unknown | (height <= 0), 0,
                 np.clip(np.rint(np.nan_to_num(surface) / pixel_m2), 0,
                         sub * sub)).astype(np.int64)
    rows, cols = height.shape
    rank = np.tile(_block_rank(sub), (rows, cols))
    kk = np.repeat(np.repeat(k, sub, 0), sub, 1)
    hh = np.repeat(np.repeat(np.nan_to_num(height), sub, 0), sub, 1)
    out = np.where(rank < kk, hh, 0.0).astype(np.float32)
    out[np.repeat(np.repeat(unknown, sub, 0), sub, 1)] = np.nan
    px = GHSL_CELL_M / sub
    return HeightRaster(out, x0, y0, px, px, GHSL_CRS, ("ghsl-built-h",))


def fetch_ghsl(bbox, cache_root: Path, *, offline: bool = False,
               read_into=None, max_pixels: int = 150_000_000
               ) -> tuple[HeightRaster, dict]:
    """GHSL height and built surface cells under ``bbox`` as a sub-pixel
    height raster (:func:`ghsl_height_raster`)."""
    read_into = read_into or (lambda url, lat, out: _read_into(
        "/vsicurl/" + url, lat, out))
    lattice = lattice_over(bbox, GHSL_CRS, GHSL_CELL_M,
                           max_pixels=max_pixels // GHSL_SUB ** 2)
    # GHSL's own grid has its origin at (-18041000, 9000000): a multiple of
    # 100 m, so the lattice's pixels are GHSL's cells.

    def make():
        h = np.full((lattice.rows, lattice.cols), np.nan, np.float32)
        s = h.copy()
        read_into(f"{GHSL_BASE}/{GHSL_HEIGHT_KEY}", lattice, h)
        read_into(f"{GHSL_BASE}/{GHSL_SURFACE_KEY}", lattice, s)
        return dict(height=h, surface=s), dict(
            source="ghsl-built-h", height=GHSL_HEIGHT_KEY,
            surface=GHSL_SURFACE_KEY)

    arrays, receipt = _cached_arrays(
        Path(cache_root) / "ghsl", _cache_key("ghsl", lattice.bounds()),
        offline, make, "GHSL BUILT-H/BUILT-S over this domain")
    raster = ghsl_height_raster(arrays["height"], arrays["surface"],
                                lattice.x0, lattice.y0)
    built = np.nan_to_num(arrays["surface"])
    receipt.update(cells=int(arrays["height"].size),
                   built_cells=int((built > 0).sum()),
                   built_without_height=int(
                       ((built > 0) & ~(np.nan_to_num(arrays["height"]) > 0))
                       .sum()))
    return raster, receipt


# --------------------------------------------------------------------------
# 3DBAG (the Netherlands, footprints with heights)
# --------------------------------------------------------------------------

def _wfs_open(url, urlopen=None):
    """GET ``url`` following redirects (308 included)."""
    if urlopen is not None:
        return urlopen(url)
    for _ in range(5):
        req = urllib.request.Request(url, method="GET")
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308) and \
                    exc.headers.get("Location"):
                url = urllib.parse.urljoin(url, exc.headers["Location"])
                continue
            raise
    raise HeightSourceRefusal("3DBAG WFS: too many redirects")


def fetch_3dbag(bbox, cache_root: Path, *, offline: bool = False,
                urlopen=None) -> tuple[Path, dict]:
    """3DBAG LoD 1.2 footprints under ``bbox`` as a GeoJSON file (lon/lat)
    whose ``height`` is the roof's 70th-percentile height above the
    building's ground (``b3_h_70p - b3_h_maaiveld``)."""
    from pyproj import Transformer
    folder = Path(cache_root) / "3dbag"
    key = _cache_key("3dbag", bbox.lon_min, bbox.lat_min, bbox.lon_max,
                     bbox.lat_max)
    path = folder / f"{key}.geojson"
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        return path, dict(doc["woof_receipt"], cached=True)
    if offline:
        raise HeightSourceRefusal(f"3DBAG footprints over this domain are not "
                                  f"in the cache ({path}) and --offline "
                                  "forbids fetching them")
    to_rd = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
    back = Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True)
    x0, y0, x1, y1 = to_rd.transform_bounds(
        bbox.lon_min, bbox.lat_min, bbox.lon_max, bbox.lat_max,
        densify_pts=32)
    features, start, skipped = [], 0, 0
    while True:
        query = urllib.parse.urlencode(dict(
            service="WFS", version="2.0.0", request="GetFeature",
            typeNames="BAG3D:lod12", outputFormat="application/json",
            srsName="EPSG:28992", count=DBAG_PAGE, startIndex=start,
            sortBy="fid",
            bbox=f"{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f},EPSG:28992"))
        with _wfs_open(f"{DBAG_WFS}?{query}", urlopen) as resp:
            page = json.loads(resp.read().decode())
        got = page.get("features", [])
        for f in got:
            props = f.get("properties") or {}
            roof, ground = props.get("b3_h_70p"), props.get("b3_h_maaiveld")
            geom = f.get("geometry") or {}
            if roof is None or ground is None or geom.get("type") not in (
                    "Polygon", "MultiPolygon"):
                skipped += 1
                continue
            polys = (geom["coordinates"] if geom["type"] == "MultiPolygon"
                     else [geom["coordinates"]])
            moved = [[[list(back.transform(x, y)) for x, y, *_ in ring]
                      for ring in poly] for poly in polys]
            features.append(dict(
                type="Feature",
                geometry=dict(type="MultiPolygon", coordinates=moved),
                properties=dict(height=float(roof) - float(ground),
                                identificatie=props.get("identificatie"))))
        if len(got) < DBAG_PAGE:
            break
        start += DBAG_PAGE
    receipt = dict(source="3dbag", layer="BAG3D:lod12", count=len(features),
                   skipped=skipped, height="b3_h_70p - b3_h_maaiveld")
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(dict(type="FeatureCollection",
                                   features=features,
                                   woof_receipt=receipt)), encoding="utf-8")
    tmp.replace(path)
    return path, dict(receipt, cached=False)


# --------------------------------------------------------------------------
# The chain
# --------------------------------------------------------------------------

def fill_holes(base: HeightRaster, extra: HeightRaster, *,
               over: bool = False) -> tuple[HeightRaster, int]:
    """``base`` with its unknown (NaN) pixels taken from ``extra``
    (resampled nearest onto ``base``'s lattice); with ``over``, every pixel
    ``extra`` knows replaces ``base``'s.  Returns the raster and the count
    of pixels taken; ``extra``'s sources join only if some, and ``base``'s
    stay only if it keeps some."""
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    holes = (np.ones(base.shape, bool) if over
             else ~np.isfinite(base.height))
    if not holes.any():
        return base, 0
    part = np.full(base.shape, np.nan, np.float32)
    reproject(np.asarray(extra.height, np.float32), part,
              src_transform=from_origin(extra.x0, extra.y0, extra.px,
                                        extra.py),
              src_crs=extra.crs, src_nodata=np.nan,
              dst_transform=from_origin(base.x0, base.y0, base.px, base.py),
              dst_crs=base.crs, dst_nodata=np.nan,
              resampling=Resampling.nearest)
    take = holes & np.isfinite(part)
    n = int(take.sum())
    if not n:
        return base, 0
    height = np.array(base.height, np.float32, copy=True)
    kept = bool((np.isfinite(height) & ~take).any())
    height[take] = part[take]
    sources = {*extra.sources, *(base.sources if kept else ())}
    return (HeightRaster(height, base.x0, base.y0, base.px, base.py,
                         base.crs, tuple(sorted(sources))), n)


def national_lidar(bbox, resolution_m: float, cache_root: Path, *,
                   which=("scotland-lidar", "ea-lidar"), offline=False,
                   min_area_m2: float = 200.0, max_pixels: int,
                   fetchers=None):
    """National lidar heights on one BNG lattice over ``bbox`` (NaN where no
    programme publishes), or ``(None, receipt)`` when none applies.

    Scottish pixels come first, English ones fill what is left."""
    fetchers = fetchers or {"scotland-lidar": fetch_scotland_lidar,
                            "ea-lidar": fetch_ea_lidar}
    boxes = {"scotland-lidar": SCOTLAND_BOX, "ea-lidar": ENGLAND_BOX}
    names = [n for n in which if _meets(bbox, boxes[n])]
    if not names:
        return None, {}
    try:
        lattice = lattice_over(bbox, BNG, max(resolution_m,
                                              LIDAR_MIN_RESOLUTION_M),
                               max_pixels=max_pixels)
    except ValueError as exc:
        raise HeightSourceRefusal(str(exc)) from None
    dsm = np.full((lattice.rows, lattice.cols), np.nan, np.float32)
    dtm = dsm.copy()
    owner = np.zeros(dsm.shape, np.int8)
    receipt = {}
    for k, name in enumerate(names, start=1):
        arrays, rec = fetchers[name](lattice, cache_root, offline=offline)
        take = np.isnan(dsm) & np.isfinite(arrays["dsm"]) & \
            np.isfinite(arrays["dtm"])
        dsm[take], dtm[take] = arrays["dsm"][take], arrays["dtm"][take]
        owner[take] = k
        receipt[name] = dict(rec, pixels=int(take.sum()))
    used = [n for k, n in enumerate(names, start=1) if (owner == k).any()]
    if not used:
        return None, receipt
    height, filt = ndsm_heights(dsm, dtm, pixel_area_m2=lattice.res ** 2,
                                min_area_m2=min_area_m2)
    receipt["ndsm"] = filt
    receipt["lattice"] = dict(crs=lattice.crs, res=lattice.res,
                              cols=lattice.cols, rows=lattice.rows)
    return lattice.raster(height, used), receipt


__all__ = [
    "BNG", "HEIGHT_CHOICES", "HeightSourceRefusal", "Lattice",
    "OdblRefusal", "fetch_3dbag", "fetch_ea_lidar", "fetch_ghsl",
    "fetch_scotland_lidar", "fill_holes", "ghsl_height_raster",
    "lattice_over", "national_lidar", "odbl_attributions", "os_square",
    "require_odbl_opt_in", "square_origin", "srsp_tile_pairs",
]
