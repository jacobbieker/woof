"""Annual anthropogenic inventory fields on a domain's mass points, their
RADM2/SORGAM speciation (WRF-Chem emiss_opt = 3) and the GOCART split of
their PM (emiss_opt = 6, :func:`inventory_field`).

Three kinds of source row are served (:func:`serves_source`):

* an inventory of global regular latitude/longitude flux densities, pinned
  archive by archive (``edgar-v81``): each variable's selector names its
  HTTPS ``url``, zip ``archive``, ``archive_sha256``, ``archive_bytes``,
  NetCDF ``member`` and ``variable``.  The archive is fetched once into the
  emission cache (``WOOF_CHEM_SOURCE_CACHE`` or ``~/.woof/chem-sources``,
  one sub-directory per source, :func:`woof.chem_emission_frames.source_cache_dir`)
  and every read checks its size and sha256 against the pin; a cached file
  whose bytes differ is refused, never re-fetched over.  The NetCDF is read
  from the zip in memory (netCDF4), its coordinates, units and shape are
  checked against the row, and a non-finite value is refused by name;
* an analytic stand-in (``format: synthetic``, ``synthetic-anthro``) that
  needs no download: Gaussian urban plumes placed relative to the domain's
  own extent plus a weak background, so a run without network still emits;
* a regional inventory the user downloads (``grid.kind:
  user_regular_latlon``, ``cams-reg-ant``): yearly NetCDF files placed in
  the same emission cache, found by species token and year, the grid read
  from the file, refused by name when absent or outside its domain
  (:mod:`woof.chem_user_inventory`).

Remap.  A row that declares ``cell_mean`` (``edgar-v81``) takes the
inventory's mean over every model cell: the cell is divided into equal parts
no wider than a quarter of an inventory cell and each takes the value of the
inventory cell its centre lies in (:func:`cell_mean`, on the model's card),
so the emitted mass is the inventory's at any model spacing.  A row that
declares ``bilinear`` (and a user inventory) is interpolated bilinearly on
the flux density, periodic in longitude on a global grid; where the caller
gives each point's cell area the frame is the FOOTPRINT MEAN
(:func:`footprint_mean`), the bilinear density averaged over a lattice of
sub-points across a north/east square of that area.

Time.  The archives are annual 2022 means.  With ``temporal_profiles``
(the forecast's ``inventory_temporal_profiles``, default ``"edgar"``) a
non-synthetic annual inventory's field at ``valid_time`` is the annual mean
times its sector temporal factor (month, day of week and hour of the local
day; :mod:`woof.chem_temporal_profiles`), whose mean over a local calendar
year is 1, so the annual total is kept.  ``"none"`` (the provider's own
default, for library callers) and the synthetic stand-in stay constant in
time, and a call without ``valid_time`` returns the annual mean.

Geometry.  Points are the domain's mass-point latitude/longitude in degrees,
of ANY shape: WRF's (ny, nx), a hex mesh's (1, ncells) or (ncells,).  Every
array returned has that shape.  No i/j structure is assumed.

The frames are host numpy arrays the emission process copies to the device;
only the ``cell_mean`` gather uses CuPy.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Mapping

import numpy as np

__all__ = ["InventoryFrames", "InventoryFrameError", "INVENTORY_PROCESSES",
           "SPECIATION_ROOT", "load_speciation", "serves_source",
           "serves_emission", "radm2_emission_frames",
           "radm2_emission_receipt", "inventory_field", "inventory_receipt",
           "InventoryError", "TableFrames", "cell_mean", "fetch",
           "frames_for_context", "is_inventory", "parts_per_cell"]

#: Process keys whose rows read their emissions through this provider (the
#: chem door's test, :func:`serves_emission`): RADM2/SORGAM's emiss_opt = 3
#: rows, and the GOCART rows of WRF-Chem's emiss_opt = 6 block
#: (``emission.inventory``), which read the inventory's own fields (bc, oc,
#: so2) or the GOCART split of its PM (:func:`inventory_field`).
INVENTORY_PROCESSES = frozenset({"emission.radm2", "emission.inventory", "emission.cbmz"})

SPECIATION_ROOT = Path(__file__).resolve().parent / "data" / "chem" / "speciation"

#: The speciation each process applies.
_PROCESS_SPECIATION = {"emission.radm2": "radm2", "emission.inventory": "gocart",
                       "emission.cbmz": "cbmz_mosaic"}

#: Selector members an inventory archive must pin for this provider.
_ARCHIVE_KEYS = ("url", "archive", "archive_sha256", "archive_bytes", "member",
                 "variable")


class InventoryError(ValueError):
    """An inventory field cannot be supplied; the message names why."""


class InventoryFrameError(InventoryError):
    """An inventory field cannot be supplied; the message names why."""


# --------------------------------------------------------------- speciation

_SPECIATION_CACHE: dict[str, tuple[dict, str]] = {}


def load_speciation(name: str = "radm2") -> tuple[dict, str]:
    """``(document, sha256)`` of ``speciation/<name>.v1.json``, validated."""
    cached = _SPECIATION_CACHE.get(name)
    if cached is not None:
        return cached
    from woof.chem_table import _validate

    path = SPECIATION_ROOT / f"{name}.v1.json"
    raw = path.read_bytes()
    document = json.loads(raw.decode("utf-8"))
    _validate(document, "speciation_file", f"speciation/{path.name}")
    if document["name"] != name:
        raise InventoryFrameError(
            f"speciation/{path.name} defines {document['name']!r}, not {name!r}")
    stray = sorted({term["field"] for row in document["outputs"].values()
                    for term in row["terms"]} - set(document["inputs"]))
    if stray:
        raise InventoryFrameError(
            f"speciation/{path.name}: terms read {stray}, which are not its inputs")
    cached = _SPECIATION_CACHE[name] = (document, hashlib.sha256(raw).hexdigest())
    return cached


# --------------------------------------------------------------------- door

def serves_source(source) -> bool:
    """Can this provider produce fields of the source row ``source``?"""
    if source.kind != "emission":
        return False
    from woof.chem_user_inventory import is_user_inventory, serves_user_source
    if is_user_inventory(source):
        return serves_user_source(source)
    if source.format == "synthetic":
        return source.remap == "analytic" and (source.grid or {}).get(
            "kind") == "analytic_plumes"
    if source.format != "netcdf" or source.remap not in ("bilinear", "cell_mean"):
        return False
    grid = source.grid or {}
    if grid.get("kind") != "regular_latlon":
        return False
    return all(all(key in (spec.get("selector") or {}) for key in _ARCHIVE_KEYS)
               and spec.get("units") == "kg m-2 s-1"
               for spec in source.variables.values())


def serves_emission(row, ref, source) -> bool:
    """Is the species row ``row``'s emission reference ``ref`` to the source
    row ``source`` one this provider serves?

    It is when the row runs an inventory process (:data:`INVENTORY_PROCESSES`),
    the source is servable, and the reference's ``field`` is an output of that
    process's speciation (an ``e_*`` name such as ``e_co`` for
    ``emission.radm2``; ``pm25_unspeciated`` or ``pm10_coarse`` for
    ``emission.inventory``) whose inputs the source carries, or, for
    ``emission.inventory`` only, one of the source's own fields (``bc``,
    ``oc``, ``so2``).
    """
    if not serves_source(source):
        return False
    for process in INVENTORY_PROCESSES & set(row.processes):
        document, _digest = load_speciation(_PROCESS_SPECIATION[process])
        if ref["field"] in document["outputs"] and set(document["inputs"]) <= set(
                source.variables):
            return True
        if process == "emission.inventory" and ref["field"] in source.variables:
            return True
    return False


# ------------------------------------------------------------------ sources

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, dest: Path, size: int) -> None:
    from woof.fetch_routes import _download_object

    _download_object(url, dest, magic="", declared_size=size)


def fetch_archive(source, field: str, cache: Path, *, download=None) -> Path:
    """The pinned archive of ``source``'s ``field`` in ``cache``, fetched once.

    A cached archive is used only when its size and sha256 equal the pin;
    otherwise it is refused by name (a changed file would be different
    emissions under the same identity).  A missing one is downloaded over
    HTTPS into a scratch file, checked against the pin, then moved in.
    """
    selector = source.variables[field]["selector"]
    name, url = selector["archive"], selector["url"]
    want_sha, want_size = selector["archive_sha256"], int(selector["archive_bytes"])
    if Path(name).name != name or not url.startswith("https://"):
        raise InventoryFrameError(
            f"{source.name}/{field}: archive {name!r} at {url!r} is not a plain "
            "file name served over HTTPS")
    cache = Path(cache)
    path = cache / name
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            staged = Path(scratch) / name
            try:
                (download or _download)(url, staged, want_size)
            except Exception as error:
                raise InventoryFrameError(
                    f"{source.name}/{field}: cannot fetch {name} from {url} "
                    f"({error}); place the pinned file at {path} (sha256 "
                    f"{want_sha}) or use a source that needs no download, such "
                    "as synthetic-anthro") from error
            _check_archive(source, field, staged, want_size, want_sha)
            staged.replace(path)
    _check_archive(source, field, path, want_size, want_sha)
    return path


def _check_archive(source, field, path: Path, size: int, sha: str) -> None:
    got_size = path.stat().st_size
    if got_size != size:
        raise InventoryFrameError(
            f"{source.name}/{field}: {path} is {got_size} bytes, the pin says "
            f"{size}; refusing a different file under the pinned identity")
    got = _sha256(path)
    if got != sha:
        raise InventoryFrameError(
            f"{source.name}/{field}: {path} has sha256 {got}, the pin says "
            f"{sha}; refusing a different file under the pinned identity")


def decode_archive(source, field: str, path: Path) -> np.ndarray:
    """``(nlat, nlon)`` float64 flux density of ``field``, south to north."""
    import netCDF4

    selector = source.variables[field]["selector"]
    grid = source.grid
    with zipfile.ZipFile(path) as archive:
        try:
            raw = archive.read(selector["member"])
        except KeyError as error:
            raise InventoryFrameError(
                f"{source.name}/{field}: {path.name} has no member "
                f"{selector['member']!r}") from error
    with netCDF4.Dataset("inventory", mode="r", memory=raw) as dataset:
        if selector["variable"] not in dataset.variables:
            raise InventoryFrameError(
                f"{source.name}/{field}: {selector['member']} has no variable "
                f"{selector['variable']!r}")
        variable = dataset.variables[selector["variable"]]
        units = getattr(variable, "units", None)
        if units != source.variables[field]["units"]:
            raise InventoryFrameError(
                f"{source.name}/{field}: file units {units!r} differ from the "
                f"row's {source.variables[field]['units']!r}")
        data = variable[:]
        masked = int(np.ma.count_masked(data))
        if masked:
            raise InventoryFrameError(
                f"{source.name}/{field}: {masked} values in {selector['member']} "
                "are the file's fill or missing value; a missing flux is not "
                "a flux")
        values = np.asarray(np.ma.getdata(data), dtype=np.float64)
        lat = np.asarray(dataset.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(dataset.variables["lon"][:], dtype=np.float64)
    shape = (int(grid["nlat"]), int(grid["nlon"]))
    if values.shape != shape:
        raise InventoryFrameError(
            f"{source.name}/{field}: {selector['variable']} is {values.shape}, "
            f"the row's grid is {shape}")
    step = float(grid["spacing_deg"])
    want_lat = float(grid["lat_first"]) + step * np.arange(shape[0])
    want_lon = float(grid["lon_first"]) + step * np.arange(shape[1])
    if (lat.shape != want_lat.shape or lon.shape != want_lon.shape
            or np.max(np.abs(lat - want_lat)) > 1e-6
            or np.max(np.abs(lon - want_lon)) > 1e-6):
        raise InventoryFrameError(
            f"{source.name}/{field}: the file's lat/lon are not the row's "
            f"{step} degree grid from ({grid['lat_first']}, {grid['lon_first']})")
    bad = int(np.count_nonzero(~np.isfinite(values)))
    if bad:
        raise InventoryFrameError(
            f"{source.name}/{field}: {bad} non-finite values in "
            f"{selector['member']}; a missing flux is not a zero flux")
    if np.any(values < 0.0):
        raise InventoryFrameError(
            f"{source.name}/{field}: negative flux densities in {selector['member']}")
    return values


# ------------------------------------------------------------------ remaps

def grid_steps(grid) -> tuple[float, float]:
    """``(latitude, longitude)`` spacing in degrees of a regular grid: one
    ``spacing_deg`` for both, or ``spacing_lat_deg``/``spacing_lon_deg``
    (CAMS-REG's 0.05 x 0.1 degree cells)."""
    if "spacing_lat_deg" in grid:
        return float(grid["spacing_lat_deg"]), float(grid["spacing_lon_deg"])
    step = float(grid["spacing_deg"])
    return step, step


def _bilinear_weights(grid, lat: np.ndarray, lon: np.ndarray):
    """``(i0, i1, j0, j1, wi, wj, outside)`` of :func:`bilinear` at the
    points; ``outside`` marks points beyond a regional grid's centres (their
    indices are clamped and must not be used)."""
    nlat, nlon = int(grid["nlat"]), int(grid["nlon"])
    step_lat, step = grid_steps(grid)
    lat0, lon0 = float(grid["lat_first"]), float(grid["lon_first"])
    periodic = abs(nlon * step - 360.0) < 1e-6
    fi = (lat - lat0) / step_lat
    if periodic:
        fj = np.mod(lon - lon0, 360.0) / step
    else:
        centre = lon0 + 0.5 * (nlon - 1) * step
        fj = (centre + np.mod(lon - centre + 180.0, 360.0) - 180.0 - lon0) / step
    tolerance = 1e-9
    outside = (fi < -tolerance) | (fi > nlat - 1 + tolerance)
    if not periodic:
        outside |= (fj < -tolerance) | (fj > nlon - 1 + tolerance)
    if grid.get("global") and periodic:
        outside = np.zeros(lat.shape, dtype=bool)
    fi = np.clip(fi, 0.0, nlat - 1.0)
    i0 = np.minimum(np.floor(fi).astype(np.int64), nlat - 2)
    wi = fi - i0
    if periodic:
        j0 = np.floor(fj).astype(np.int64) % nlon
        wj = fj - np.floor(fj)
        j1 = (j0 + 1) % nlon
    else:
        fj = np.clip(fj, 0.0, nlon - 1.0)
        j0 = np.minimum(np.floor(fj).astype(np.int64), nlon - 2)
        wj = fj - j0
        j1 = j0 + 1
    return i0, i0 + 1, j0, j1, wi, wj, outside


def _apply(values, weights):
    i0, i1, j0, j1, wi, wj = weights[:6]
    return ((1.0 - wi) * ((1.0 - wj) * values[i0, j0] + wj * values[i0, j1])
            + wi * ((1.0 - wj) * values[i1, j0] + wj * values[i1, j1]))


def bilinear(values: np.ndarray, grid, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of a regular south-to-north grid at points.

    A grid spanning 360 degrees of longitude wraps; a ``global`` grid clamps
    latitude to its first/last row beyond the outermost centres (the polar
    half-cells).  A regional grid refuses any point outside its centres:
    extrapolating would invent emissions where the inventory says nothing.
    """
    nlat, nlon = values.shape
    weights = _bilinear_weights(grid, lat, lon)
    outside = weights[6]
    if np.any(outside):
        step_lat, step = grid_steps(grid)
        lat0, lon0 = float(grid["lat_first"]), float(grid["lon_first"])
        raise InventoryFrameError(
            f"{int(np.count_nonzero(outside))} points lie outside the source "
            f"grid's cell centres ({lat0:.4f}..{lat0 + (nlat - 1) * step_lat:.4f} N, "
            f"{lon0:.4f}..{lon0 + (nlon - 1) * step:.4f} E); the inventory has no "
            "value there")
    return _apply(values, weights)


#: Upper bound on the footprint lattice side (n**2 sub-points per cell).
FOOTPRINT_MAX_SIDE = 16

#: The sphere the footprint offsets are measured on (EDGAR's authalic radius).
FOOTPRINT_EARTH_RADIUS_M = 6371007.2


def footprint_side(grid, cell_area_m2: np.ndarray | None,
                   lat: np.ndarray | None = None) -> int:
    """The lattice side ``n`` :func:`footprint_mean` uses: the smallest n
    whose sub-point spacing (cell side / n) is at most half the source's
    spacing, meridional or zonal (the zonal one shrinks with cos(latitude),
    taken at the domain's largest |latitude|), at least 1, at most
    :data:`FOOTPRINT_MAX_SIDE`."""
    if cell_area_m2 is None:
        return 1
    side = math.sqrt(float(np.max(cell_area_m2)))
    step_lat, step_lon = grid_steps(grid)
    zonal = math.radians(step_lon) * FOOTPRINT_EARTH_RADIUS_M
    if lat is not None:
        zonal *= max(math.cos(math.radians(float(np.max(np.abs(lat))))), 1e-3)
    spacing = min(math.radians(step_lat) * FOOTPRINT_EARTH_RADIUS_M, zonal)
    return int(min(FOOTPRINT_MAX_SIDE, max(1, math.ceil(2.0 * side / spacing - 1e-9))))


class FootprintRemap:
    """The footprint lattice of a set of points on one source grid, built
    once and applied to every field on that grid (:func:`footprint_mean`).

    Each point's n x n sub-points are spread evenly over a north/east square
    of its cell area centred on it.  On a regional grid, sub-points beyond
    the grid's centres are dropped and the mean is over those inside; a
    point whose own centre is outside is refused as :func:`bilinear` does.
    """

    def __init__(self, grid, lat: np.ndarray, lon: np.ndarray,
                 cell_area_m2: np.ndarray | None):
        self.side = footprint_side(grid, cell_area_m2, lat)
        centre = _bilinear_weights(grid, lat, lon)
        if np.any(centre[6]):
            # The message (and refusal) of the centre sample.
            bilinear(np.zeros((int(grid["nlat"]), int(grid["nlon"]))), grid, lat, lon)
        if self.side == 1:
            self._subs = [centre]
            self._count = None
            return
        radius = FOOTPRINT_EARTH_RADIUS_M
        half = 0.5 * np.sqrt(np.asarray(cell_area_m2, np.float64).reshape(lat.shape))
        dlat = np.degrees(half / radius)
        coslat = np.maximum(np.cos(np.radians(lat)), 1e-6)
        dlon = np.degrees(half / (radius * coslat))
        offsets = (np.arange(self.side, dtype=np.float64) + 0.5) * (2.0 / self.side) - 1.0
        self._subs = []
        count = np.zeros(lat.shape, dtype=np.float64)
        for oy in offsets:
            sub_lat = np.clip(lat + oy * dlat, -90.0, 90.0)
            for ox in offsets:
                weights = _bilinear_weights(grid, sub_lat, lon + ox * dlon)
                count += ~weights[6]
                self._subs.append(weights)
        self._count = count

    def __call__(self, values: np.ndarray) -> np.ndarray:
        if self._count is None:
            return _apply(values, self._subs[0])
        total = np.zeros(self._count.shape, dtype=np.float64)
        for weights in self._subs:
            total += np.where(weights[6], 0.0, _apply(values, weights))
        return total / self._count


def footprint_mean(values: np.ndarray, grid, lat: np.ndarray, lon: np.ndarray,
                   cell_area_m2: np.ndarray | None) -> tuple[np.ndarray, int]:
    """``(frame, n)``: the bilinear density averaged over each point's
    footprint (a square of ``cell_area_m2`` centred on it, sampled on an
    n x n lattice of cell-centred sub-points; :func:`footprint_side`).
    ``n == 1`` is :func:`bilinear` itself.  Sub-points take their own
    point's cell size, so a domain of mixed cell sizes is averaged cell by
    cell."""
    remap = FootprintRemap(grid, lat, lon, cell_area_m2)
    return remap(values), remap.side


def _unwrapped(lon: np.ndarray) -> np.ndarray:
    """Longitudes continuous about their circular mean (no dateline cut)."""
    rad = np.radians(lon)
    centre = math.degrees(math.atan2(float(np.mean(np.sin(rad))),
                                     float(np.mean(np.cos(rad)))))
    return centre + np.mod(lon - centre + 180.0, 360.0) - 180.0


def synthetic_shape(grid, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """The dimensionless pattern every synthetic field scales (see the row)."""
    radius = float(grid["earth_radius_m"])
    ulon = _unwrapped(lon)
    lat_lo, lat_hi = float(lat.min()), float(lat.max())
    lon_lo, lon_hi = float(ulon.min()), float(ulon.max())
    phi = np.radians(lat)
    shape = np.full(lat.shape, float(grid["background_fraction"]))
    for plume in grid["plumes"]:
        fy, fx = plume["at"]
        clat = math.radians(lat_lo + fy * (lat_hi - lat_lo))
        clon = math.radians(lon_lo + fx * (lon_hi - lon_lo))
        dphi = phi - clat
        dlam = np.radians(ulon) - clon
        h = (np.sin(0.5 * dphi) ** 2
             + np.cos(phi) * math.cos(clat) * np.sin(0.5 * dlam) ** 2)
        distance = 2.0 * radius * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
        sigma = float(plume["sigma_km"]) * 1000.0
        shape += float(plume["scale"]) * np.exp(-0.5 * (distance / sigma) ** 2)
    return shape


# ---------------------------------------------------------------- provider

class InventoryFrames:
    """Inventory fields on one domain's mass points, in kg m-2 s-1.

    ``latitude``/``longitude``: degrees, any equal shapes.  ``cell_area_m2``
    (optional, same shape) is each point's cell area; with it, receipts carry
    domain totals (WRF: dx*dy/(msftx*msfty)).  ``catalog``: the chem catalog
    (default :func:`woof.chem_table.catalog`).  ``cache_dir``: overrides the
    per-source cache directory.  ``download(url, dest, size)``: the transport
    (default the engine's HTTPS download).  ``temporal_profiles``: one of
    :data:`woof.chem_temporal_profiles.PROFILE_CHOICES`; ``"none"`` keeps
    every field at its annual mean.
    """

    def __init__(self, latitude, longitude, *, cell_area_m2=None, catalog=None,
                 cache_dir=None, download=None, temporal_profiles="none"):
        lat = np.asarray(latitude, dtype=np.float64)
        lon = np.asarray(longitude, dtype=np.float64)
        if lat.shape != lon.shape or lat.size == 0:
            raise InventoryFrameError(
                f"latitude {lat.shape} and longitude {lon.shape} must be equal, "
                "non-empty shapes")
        if not (np.all(np.isfinite(lat)) and np.all(np.isfinite(lon))
                and np.all(np.abs(lat) <= 90.0)):
            raise InventoryFrameError("latitude/longitude must be finite degrees")
        self.shape = lat.shape
        self._lat = np.ascontiguousarray(lat.reshape(-1))
        self._lon = np.ascontiguousarray(lon.reshape(-1))
        self.cell_area_m2 = None
        if cell_area_m2 is not None:
            area = np.asarray(cell_area_m2, dtype=np.float64)
            if area.shape != self.shape or not np.all(area > 0.0):
                raise InventoryFrameError(
                    f"cell_area_m2 must be positive with shape {self.shape}")
            self.cell_area_m2 = area
        from woof.chem_temporal_profiles import TemporalProfiles

        self.temporal = TemporalProfiles(temporal_profiles, self._lat, self._lon)
        self._profiled: dict[str, bool] = {}
        self._catalog = catalog
        self._cache_dir = None if cache_dir is None else Path(cache_dir)
        self._download = download
        self._fields: dict[tuple[str, str], np.ndarray] = {}
        self._remaps: dict[str, FootprintRemap] = {}
        self._resolved: dict = {}
        #: (source, field) -> what produced it (archive pins or the pattern).
        self.receipts: dict[tuple[str, str], dict] = {}

    def source(self, name: str):
        catalog = self._catalog
        if catalog is None:
            from woof.chem_table import catalog as load

            catalog = self._catalog = load()
        row = catalog.sources.get(name)
        if row is None:
            raise InventoryFrameError(
                f"no chem source row {name!r} (woof/data/chem/sources/)")
        if not serves_source(row):
            raise InventoryFrameError(
                f"source {name!r} is not an inventory this provider serves "
                "(a pinned regular lat/lon NetCDF on a cell_mean or bilinear remap, or a "
                "synthetic analytic row)")
        return row

    def _remap(self, row, grid=None) -> FootprintRemap:
        """The points' footprint remap onto ``row``'s grid (or ``grid``, read
        from a user file), built once per grid (every field of an inventory
        shares it)."""
        grid = dict(row.grid if grid is None else grid)
        key = json.dumps(grid, sort_keys=True, default=str)
        remap = self._remaps.get(key)
        if remap is None:
            area = (None if self.cell_area_m2 is None
                    else self.cell_area_m2.reshape(-1))
            remap = self._remaps[key] = FootprintRemap(
                grid, self._lat, self._lon, area)
        return remap

    def _user_files(self, row):
        """The resolved year and files of a user-file inventory, once."""
        resolved = self._resolved.get(row.name)
        if resolved is None:
            from woof.chem_user_inventory import UserInventoryError, resolve_files
            try:
                resolved = resolve_files(row, self._cache(row.name))
            except UserInventoryError as error:
                raise InventoryFrameError(str(error)) from None
            self._resolved[row.name] = resolved
        return resolved

    def _user_field(self, row, field: str) -> tuple[np.ndarray, dict]:
        """``(values on the points, receipt)`` of a user-file inventory."""
        from woof.chem_user_inventory import UserInventoryError, decode_user_file

        spec = row.variables[field]
        if spec.get("absent") is True:
            return (np.zeros(self._lat.shape, dtype=np.float64),
                    {"absent": True, "why": spec.get("why", "")})
        domain = row.grid["domain"]
        wrapped = np.mod(self._lon + 180.0, 360.0) - 180.0
        outside = ((self._lat < domain["lat_south"]) | (self._lat > domain["lat_north"])
                   | (wrapped < domain["lon_west"]) | (wrapped > domain["lon_east"]))
        if np.any(outside):
            raise InventoryFrameError(
                f"{row.name} covers {domain['lat_south']}..{domain['lat_north']} N, "
                f"{domain['lon_west']}..{domain['lon_east']} E only, and "
                f"{int(np.count_nonzero(outside))} of this domain's points lie "
                "outside it.  WOOF does not splice two inventories, so run "
                "chem_sources = \"edgar-v81\" (global) for this domain, or move "
                "it inside.")
        resolved = self._user_files(row)
        path = resolved.files[field]
        try:
            grid_values, grid, facts = decode_user_file(row, field, path)
        except UserInventoryError as error:
            raise InventoryFrameError(str(error)) from None
        try:
            remap = self._remap(row, grid)
        except InventoryFrameError as error:
            domain = row.grid["domain"]
            raise InventoryFrameError(
                f"{row.name} covers {domain['lat_south']}..{domain['lat_north']} N, "
                f"{domain['lon_west']}..{domain['lon_east']} E only ({error}); "
                "this domain reaches outside it.  WOOF does not splice two "
                "inventories, so run chem_sources = \"edgar-v81\" (global) for "
                "this domain, or move it inside.") from None
        receipt = {"user_file": path.name, "year": resolved.year, **facts,
                   "remap": (row.remap if remap.side == 1
                             else f"{row.remap}_footprint_mean"),
                   "footprint_side": remap.side}
        return remap(grid_values), receipt

    def _cell_mean_field(self, row, field: str) -> tuple[np.ndarray, dict]:
        """``(values on the points, receipt)`` of a ``cell_mean`` inventory."""
        import cupy as cp

        path = fetch(row, cache=self._cache(row.name), fields=(field,))[field]
        shape = self.shape if len(self.shape) == 2 else (1, -1)
        lat, lon = self._lat.reshape(shape), self._lon.reshape(shape)
        parts = 1
        if self.cell_area_m2 is not None:
            widest = math.sqrt(float(self.cell_area_m2.max()))
            parts = parts_per_cell(row, lat, widest, 1.0)
        values = cp.asnumpy(cell_mean(read(row, field, path), row, lat, lon, parts))
        selector = row.variables[field]["selector"]
        return values.astype(np.float64).reshape(-1), {
            "archive": selector["archive"],
            "archive_sha256": selector["archive_sha256"],
            "archive_bytes": int(selector["archive_bytes"]),
            "member": selector["member"],
            "remap": row.remap, "parts_per_cell": parts}

    def _cache(self, name: str) -> Path:
        if self._cache_dir is not None:
            return self._cache_dir / name
        from woof.chem_emission_frames import source_cache_dir

        return source_cache_dir(name)

    def profiled(self, source: str) -> bool:
        """Do ``source``'s fields take the temporal profiles?  A non-synthetic
        annual inventory does while the provider's profiles are on."""
        if not self.temporal.active:
            return False
        known = self._profiled.get(source)
        if known is None:
            row = self.source(source)
            persistence = str((row.time or {}).get("persistence", ""))
            known = self._profiled[source] = (
                row.format != "synthetic" and persistence.startswith("annual"))
        return known

    def time_key(self, source: str, valid_time: datetime | None):
        """Equal keys, equal frames: None while ``source`` is constant in
        time, else the UTC instant its profiles are evaluated at."""
        if valid_time is None or not self.profiled(source):
            return None
        return self.temporal.time_key(valid_time)

    def time_profile(self, source: str, valid_time: datetime | None = None):
        """The receipt's ``time_profile`` entry for ``source``."""
        if not self.profiled(source):
            return "annual_mean_constant"
        return self.temporal.receipt(valid_time)

    def field(self, source: str, field: str, valid_time: datetime | None = None
              ) -> np.ndarray:
        """``field`` of ``source`` on the points (shape of ``latitude``), float64
        kg m-2 s-1: the annual mean, times the field's temporal factor at
        ``valid_time`` when the source is profiled (:meth:`profiled`)."""
        annual = self._annual(source, field)
        if valid_time is None or not self.profiled(source):
            return annual
        factor = self.temporal.factor(field, valid_time).reshape(self.shape)
        return annual * factor

    def _annual(self, source: str, field: str) -> np.ndarray:
        key = (source, field)
        cached = self._fields.get(key)
        if cached is None:
            row = self.source(source)
            if field not in row.variables:
                raise InventoryFrameError(
                    f"source {source!r} has no field {field!r} (it carries "
                    f"{sorted(row.variables)})")
            if (row.grid or {}).get("kind") == "user_regular_latlon":
                values, self.receipts[key] = self._user_field(row, field)
            elif row.format == "synthetic":
                peak = float(row.variables[field]["peak"])
                values = peak * synthetic_shape(row.grid, self._lat, self._lon)
                self.receipts[key] = {"synthetic": True, "peak": peak,
                                      "pattern": "analytic_plumes"}
            elif row.remap == "cell_mean":
                values, self.receipts[key] = self._cell_mean_field(row, field)
            else:
                path = fetch_archive(row, field, self._cache(source),
                                     download=self._download)
                grid_values = decode_archive(row, field, path)
                remap = self._remap(row)
                values = remap(grid_values)
                selector = row.variables[field]["selector"]
                self.receipts[key] = {
                    "archive": selector["archive"],
                    "archive_sha256": selector["archive_sha256"],
                    "archive_bytes": int(selector["archive_bytes"]),
                    "member": selector["member"],
                    "remap": (row.remap if remap.side == 1
                              else f"{row.remap}_footprint_mean"),
                    "footprint_side": remap.side}
            cached = values.reshape(self.shape)
            cached.setflags(write=False)
            self._fields[key] = cached
        return cached

    def at(self, source: str, field: str, valid_time: datetime | None = None):
        """The SourceFrames call shape (:mod:`woof.chem_emission_frames`)."""
        return self.field(source, field, valid_time)


# ------------------------------------------------------------------ GOCART

def inventory_field(provider: InventoryFrames, source: str, field: str,
                    valid_time: datetime | None = None) -> np.ndarray:
    """One ``emission.inventory`` frame of ``source`` on the provider's points,
    float64: the source's own ``field`` (kg m-2 s-1), or the output ``field``
    of the GOCART split (``speciation/gocart.v1.json``, ug m-2 s-1), the sum
    of its terms clamped at zero where the split says so.  The species row's
    emission ``weight`` converts either to WRF's emis_ant units."""
    row = provider.source(source)
    if field in row.variables:
        return provider.field(source, field, valid_time)
    document, _digest = load_speciation("gocart")
    spec = document["outputs"].get(field)
    if spec is None:
        raise InventoryFrameError(
            f"{field!r} is neither a field of source {source!r} "
            f"({sorted(row.variables)}) nor an output of the GOCART split "
            f"({sorted(document['outputs'])})")
    total = np.zeros(provider.shape, dtype=np.float64)
    for term in spec["terms"]:
        total += float(term["weight"]) * provider.field(source, term["field"],
                                                        valid_time)
    if spec["clamp_at_zero"]:
        np.maximum(total, 0.0, out=total)
    return total


def inventory_receipt(provider: InventoryFrames, source: str,
                      fields: dict[str, np.ndarray],
                      valid_time: datetime | None = None) -> dict:
    """What the forecast receipt records about the ``emission.inventory``
    frames ``fields`` ({field: frame}) read from ``source`` at
    ``valid_time``: the row file and its bytes, the archives behind every
    field read, the split's digest, the time profile, and each field's
    domain total per second (None without the provider's ``cell_area_m2``;
    kg s-1 for a source field, ug s-1 for a split output)."""
    row = provider.source(source)
    _document, digest = load_speciation("gocart")
    archives = {field: dict(receipt) for (name, field), receipt
                in sorted(provider.receipts.items())
                if name == source and not receipt.get("synthetic")}
    area = provider.cell_area_m2
    totals = {name: (None if area is None else
                     float(np.sum(np.asarray(frame, np.float64) * area)))
              for name, frame in sorted(fields.items())}
    catalog = provider._catalog
    if catalog is None:
        from woof.chem_table import catalog as load
        catalog = load()
    return {
        "source": source,
        "source_file": f"woof/data/chem/{row.source_file}",
        "source_sha256": _source_sha256(catalog, row),
        "synthetic": row.format == "synthetic",
        "archives": archives,
        "speciation": "woof/data/chem/speciation/gocart.v1.json",
        "speciation_sha256": digest,
        "time_profile": provider.time_profile(source, valid_time),
        "totals_per_second": totals,
    }


# ------------------------------------------------------------------- RADM2

def radm2_emission_frames(provider: InventoryFrames, source: str,
                          valid_time: datetime | None = None
                          ) -> dict[str, np.ndarray]:
    """``{e_name: float32 array}`` for every name in
    :data:`woof.core.chem_radm2_emiss.EMISSIONS`, in WRF emis_ant units
    (gases mol km-2 hr-1, aerosols ug m-2 s-1), each C-contiguous with the
    provider's point shape (a 2-D (ny, nx) frame is level 1 for
    launch_radm2_emiss).  Rows the speciation leaves without terms are
    zeros; every other row is the float64 sum of its terms, clamped at zero
    where the speciation says so, rounded once to float32.
    """
    from woof.core.chem_radm2_emiss import EMISSIONS

    return speciation_frames(provider, source, valid_time, "radm2", EMISSIONS)


def speciation_frames(provider: InventoryFrames, source: str, valid_time, speciation: str,
                      names) -> dict[str, np.ndarray]:
    """:func:`radm2_emission_frames` for the speciation ``speciation`` and its rows ``names``."""
    EMISSIONS = tuple(names)
    document, _digest = load_speciation(speciation)
    outputs = document["outputs"]
    missing = [name for name in EMISSIONS if name not in outputs]
    if missing:
        raise InventoryFrameError(
            f"speciation {speciation} has no rows for {missing}, which its "
            "emission process reads")
    inputs = {}

    def read(field):
        values = inputs.get(field)
        if values is None:
            values = inputs[field] = provider.field(source, field, valid_time)
        return values

    totals = {}
    for name in EMISSIONS:
        spec = outputs[name]
        total = np.zeros(provider.shape, dtype=np.float64)
        for term in spec["terms"]:
            total += float(term["weight"]) * read(term["field"])
        if spec["clamp_at_zero"]:
            np.maximum(total, 0.0, out=total)
        totals[name] = total
    for cap in document.get("caps", ()):
        members = cap["members"]
        limit = float(cap["limit"]["weight"]) * read(cap["limit"]["field"])
        summed = sum(totals[name] for name in members)
        over = summed > limit
        if np.any(over):
            scale = np.where(over, limit / np.where(over, summed, 1.0), 1.0)
            for name in members:
                totals[name] = totals[name] * scale
    return {name: np.ascontiguousarray(totals[name], dtype=np.float32)
            for name in EMISSIONS}


def _source_sha256(catalog, row) -> str:
    """The row file's sha256 as its catalog recorded it at load; a catalog
    that records none (a hand-built test catalog) hashes the packaged file."""
    hashes = getattr(catalog, "file_hashes", None)
    if hashes is not None and row.source_file in hashes:
        return hashes[row.source_file]
    from woof.chem_table import CHEM_DATA_ROOT
    return hashlib.sha256((CHEM_DATA_ROOT / row.source_file).read_bytes()).hexdigest()


def radm2_emission_receipt(provider: InventoryFrames, source: str,
                           frames: dict[str, np.ndarray],
                           valid_time: datetime | None = None, speciation: str = "radm2") -> dict:
    """What the forecast receipt records about ``frames`` from ``source``.

    Keys: ``source``, ``source_file``, ``source_sha256`` (the row file's
    bytes), ``synthetic``, ``archives`` ({field: {archive, archive_sha256,
    archive_bytes, member, remap}}, empty for synthetic), ``speciation``,
    ``speciation_sha256``, ``time_profile``, ``valid_time``, ``units``
    ({e_name: units}), and ``totals``: per e_name the domain sum, gases in
    mol hr-1, aerosols in ug s-1 (None without the provider's
    ``cell_area_m2``).
    """
    row = provider.source(source)
    document, digest = load_speciation(speciation)
    fields = sorted({term["field"] for spec in document["outputs"].values()
                     for term in spec["terms"]})
    archives = {}
    for field in fields:
        receipt = provider.receipts.get((source, field))
        if receipt is None:
            raise InventoryFrameError(
                f"{source}/{field} was never read by this provider; build the "
                "frames before their receipt")
        if not receipt.get("synthetic"):
            archives[field] = dict(receipt)
    area = provider.cell_area_m2
    totals = {}
    for name, frame in frames.items():
        units = document["outputs"][name]["units"]
        if area is None:
            totals[name] = None
        elif units == "mol km-2 hr-1":
            totals[name] = float(np.sum(frame.astype(np.float64) * area * 1.0e-6))
        else:
            totals[name] = float(np.sum(frame.astype(np.float64) * area))
    catalog = provider._catalog
    if catalog is None:
        from woof.chem_table import catalog as load
        catalog = load()
    return {
        "source": source,
        "source_file": f"woof/data/chem/{row.source_file}",
        # The bytes the provider's catalog loaded the row from.
        "source_sha256": _source_sha256(catalog, row),
        "synthetic": row.format == "synthetic",
        "archives": archives,
        "speciation": f"woof/data/chem/speciation/{speciation}.v1.json",
        "speciation_sha256": digest,
        "time_profile": provider.time_profile(source, valid_time),
        "valid_time": None if valid_time is None else valid_time.isoformat(),
        "units": {name: document["outputs"][name]["units"] for name in frames},
        "totals": totals,
    }


# ---------------------------------------------------- the mean over each cell

EARTH_RADIUS_M = 6370000.0
#: A part's width, as a fraction of an inventory cell.
PART_FRACTION = 0.25


def is_inventory(row) -> bool:
    """A source row whose fields are pinned archives of an annual flux."""
    return (getattr(row, "kind", None) == "emission"
            and getattr(row, "remap", None) == "cell_mean"
            and all(isinstance(spec.get("selector"), Mapping) and spec["selector"].get("url")
                    for spec in row.variables.values()))


def fetch(row, *, cache=None, fields=None, progress=None) -> dict:
    """``{field: NetCDF path}``, downloading only what the cache lacks."""
    from woof.chem_emission_frames import source_cache_dir
    from woof.chem_source_netcdf import file_sha256
    from woof.fetch_routes import _download_object

    say = progress or (lambda text: print(text, file=sys.stderr, flush=True))
    cache = Path(cache) if cache is not None else source_cache_dir(row.name)
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for field in fields or sorted(row.variables):
        pin = row.variables[field]["selector"]
        path = cache / pin["member"]
        note = path.with_suffix(path.suffix + ".receipt.json")
        if path.is_file() and note.is_file():
            kept = json.loads(note.read_text())
            if (kept["archive_sha256"] == pin["archive_sha256"]
                    and kept["sha256"] == file_sha256(path)):
                paths[field] = path
                continue
        say(f"emission: downloading {row.name} {field} "
            f"({pin['archive_bytes'] / 1e6:.0f} MB; kept for later runs)")
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            archive = Path(scratch) / pin["archive"]
            got = _download_object(pin["url"], archive, magic="PK")
            if (got["bytes"], got["sha256"]) != (pin["archive_bytes"], pin["archive_sha256"]):
                raise InventoryError(
                    f"{row.name}: {pin['url']} gave {got['bytes']} bytes with SHA-256 "
                    f"{got['sha256']}, not the pinned {pin['archive_bytes']} and "
                    f"{pin['archive_sha256']}; the publisher changed the file or the "
                    "download was altered, so it is not used")
            with zipfile.ZipFile(archive) as bundle:
                bundle.extract(pin["member"], scratch)
            (Path(scratch) / pin["member"]).replace(path)
        note.write_text(json.dumps({**got, "archive_sha256": pin["archive_sha256"],
                                    "sha256": file_sha256(path)}, sort_keys=True) + "\n")
        paths[field] = path
    return paths


def read(row, field: str, path):
    """The global flux as float32 ``(nlat, nlon)``, south to north from -90."""
    import numpy as np
    from woof import netcdf_bridge

    spec, grid = row.variables[field], row.grid
    shape = (grid["nlat"], grid["nlon"])
    with netcdf_bridge.open_dataset(path) as dataset:
        variable = dataset.variables[spec["selector"]["variable"]]
        if getattr(variable, "units", None) not in (spec["units"], None):
            raise InventoryError(f"{row.name} {field}: the file is in {variable.units!r}, the row in "
                                 f"{spec['units']!r}; the emission would have the wrong scale")
        latitude = np.asarray(dataset.variables["lat"][:], dtype=np.float64)
        longitude = np.asarray(dataset.variables["lon"][:], dtype=np.float64)
        values = np.asarray(variable[:], dtype=np.float32)
    values = values.reshape(values.shape[-2:])
    step = grid["spacing_deg"]
    for axis, first, count in ((latitude, grid["lat_first"], shape[0]),
                               (longitude, grid["lon_first"], shape[1])):
        if axis.size != count or abs(axis[0] - first) > 1e-3 or abs(
                axis[-1] - (first + step * (count - 1))) > 1e-3:
            raise InventoryError(f"{row.name} {field}: the file's coordinates are not the row's grid; "
                                 "cities would be put in the wrong place")
    if values.shape != shape:
        raise InventoryError(f"{row.name} {field}: the flux is {values.shape}, the row's grid {shape}")
    return np.where(np.isfinite(values) & (values > 0), values, np.float32(0))


def parts_per_cell(row, latitude, dx_m: float, map_factors) -> int:
    """Parts along each side of a model cell (see the module docstring)."""
    import numpy as np

    widest = float(np.abs(np.asarray(latitude)).max())
    inventory_m = math.radians(row.grid["spacing_deg"]) * EARTH_RADIUS_M * max(
        math.cos(math.radians(widest)), 0.05)
    cell_m = float(dx_m) / float(np.asarray(map_factors).min())
    return max(1, math.ceil(cell_m / (PART_FRACTION * inventory_m)))


def cell_mean(flux, row, latitude, longitude, parts: int):
    """The inventory's mean over every model cell, float32 on the card."""
    import cupy as cp

    lat = cp.asarray(latitude, dtype=cp.float64)
    lon = cp.asarray(longitude, dtype=cp.float64)
    grid = row.grid
    step, nlat, nlon = grid["spacing_deg"], grid["nlat"], grid["nlon"]

    def slopes(values, wrap):
        out = []
        for axis in (0, 1):
            if values.shape[axis] == 1:
                out.append(cp.zeros_like(values))
                continue
            across = cp.diff(values, axis=axis)
            if wrap:
                across = (across + 180.0) % 360.0 - 180.0
            first, last = [slice(None)] * 2, [slice(None)] * 2
            first[axis], last[axis] = slice(0, 1), slice(-1, None)
            wide = cp.concatenate((across[tuple(first)], across, across[tuple(last)]), axis=axis)
            low, high = [slice(None)] * 2, [slice(None)] * 2
            low[axis], high[axis] = slice(0, -1), slice(1, None)
            out.append(0.5 * (wide[tuple(low)] + wide[tuple(high)]))
        return out

    lat_j, lat_i = slopes(lat, False)
    lon_j, lon_i = slopes(lon, True)
    flux = cp.asarray(flux, dtype=cp.float32)
    total = cp.zeros(lat.shape, dtype=cp.float64)
    for b in range(parts):
        for a in range(parts):
            dj, di = (b + 0.5) / parts - 0.5, (a + 0.5) / parts - 0.5
            y = lat + dj * lat_j + di * lat_i
            x = lon + dj * lon_j + di * lon_i
            j = cp.clip(cp.floor((y - grid["lat_first"]) / step + 0.5), 0, nlat - 1).astype(cp.int32)
            i = (cp.floor((x - grid["lon_first"]) / step + 0.5) % nlon).astype(cp.int32)
            total += flux[j, i]
    return (total / (parts * parts)).astype(cp.float32)


class TableFrames:
    """The inventory on one domain's mass grid, read once and held.

    ``at(source, field, valid_time)`` is the call of every other frame
    provider; an annual mean is the same at every time.
    """

    def __init__(self, table, *, latitude, longitude, map_factors, dx_m, cache=None):
        self.table = table
        self.latitude, self.longitude = latitude, longitude
        self.map_factors, self.dx_m = map_factors, float(dx_m)
        self.cache = cache
        self._planes: dict = {}

    def at(self, source: str, field: str, valid_time=None):
        del valid_time
        plane = self._planes.get((source, field))
        if plane is None:
            row = self.table.sources[source]
            if not is_inventory(row):
                raise InventoryError(f"{source} is not an annual inventory with pinned files")
            path = fetch(row, cache=self.cache, fields=(field,))[field]
            parts = parts_per_cell(row, self.latitude, self.dx_m, self.map_factors)
            plane = self._planes[source, field] = cell_mean(
                read(row, field, path), row, self.latitude, self.longitude, parts)
        return plane


def frames_for_context(ctx):
    """``ctx.frames`` when the driver hands one over, else this domain's own,
    built once and kept on its chemistry state."""
    if getattr(ctx, "frames", None) is not None:
        return ctx.frames
    chem = ctx.state.chem
    frames = getattr(chem, "table_frames", None)
    if frames is None:
        import cupy as cp

        frames = chem.table_frames = TableFrames(
            ctx.table, latitude=cp.asnumpy(cp.asarray(ctx.met("xlat"))),
            longitude=cp.asnumpy(cp.asarray(ctx.met("xlong"))),
            map_factors=cp.asnumpy(cp.asarray(ctx.state.msft)), dx_m=float(ctx.cfg.dx))
    return frames
