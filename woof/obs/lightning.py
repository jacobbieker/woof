"""Lightning flashes: readers and gridding onto a WRF grid (EXPERIMENTAL).

Two inputs are read:

* **MTG Lightning Imager L2 "Lightning Flashes" (LI-2-LFL)** NetCDF files
  from the EUMETSAT Data Store. One record per flash: the radiance-weighted
  ``latitude``/``longitude``, ``flash_time`` in seconds since 2000-01-01
  00:00 UTC (the epoch satpy's ``li_l2_nc`` reader applies),
  ``flash_duration`` in ms, ``flash_footprint`` in km2 and
  ``flash_filter_confidence``. The variables are at the file root or in a
  ``data`` group; both layouts are read. Latitude and longitude are packed
  integers with CF ``scale_factor``/``add_offset``, which netCDF4 unpacks.
* **Generic flash tables** (CSV with ``time``, ``lat`` and ``lon`` columns:
  ISO-8601 times or epoch seconds). Ground networks (SAWS SALDN, WWLLN,
  GLD360, ENTLN) deliver points in some variant of this shape.

:func:`grid_flashes` counts flashes per cell of a WRF mass grid in one time
window. It does not compute flash extent density: LI-2-LFL gives one centroid
per flash, and the footprint is not a shape. The count can be aggregated over
``aggregate`` x ``aggregate`` blocks and spread back to every cell of the
block. That is the procedure Fierro et al. (2014, ICAE preprint) used to
project a 9 km lightning grid onto 3 km and 1 km nests: every nest then sees
the same flash rate and the same lit area.

The result is a :class:`LightningGrid`, written as ``gpuwm-obs.lightning-grid.v1``
NetCDF. :mod:`woof.da.lightning` turns it into water-vapour nudging and
pseudo-humidity observations.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

SCHEMA = "gpuwm-obs.lightning-grid.v1"
#: LI-2-LFL's time origin (satpy ``LINCFileHandler.apply_seconds_to_datetime``).
LI_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
_EARTH_RADIUS_M = 6370000.0  # WRF's sphere


@dataclass(frozen=True)
class FlashRateUnit:
    """The unit a gridded flash rate is expressed in: flashes per ``area_km2`` per ``seconds``."""

    area_km2: float
    seconds: float
    basis: str


#: Flash rate units by product key.  The unit is a property of the product (and of the method that
#: consumes it), not a global default.  ``wrfda`` is the lane key of WRFDA's lightning assimilation:
#: the convention its ``min_flashrate`` bins are compared with (9 km x 9 km, 30 min).
FLASH_RATE_UNITS: dict[str, FlashRateUnit] = {
    "mtg-li-lfl": FlashRateUnit(9.0, 600.0, "Fierro et al. (2012): flashes per 9 km2 per 10 min"),
    "glm": FlashRateUnit(9.0, 600.0, "Fierro et al. (2012): flashes per 9 km2 per 10 min"),
    "wrfda": FlashRateUnit(81.0, 1800.0, "WRFDA lightning assimilation: flashes per 81 km2 per 30 min"),
}


def resolve_flash_unit(product: str | None, area_km2: float | None = None,
                       seconds: float | None = None) -> FlashRateUnit:
    """The flash rate unit for ``product`` (a key of :data:`FLASH_RATE_UNITS`).

    Both ``area_km2`` and ``seconds`` given: that explicit unit (basis ``explicit``), whatever the product.
    One of them: refused.  Neither and an unregistered or missing product: refused by name.
    """
    if (area_km2 is None) != (seconds is None):
        raise ValueError("give both the reference area (km2) and the reference interval (s), or neither")
    if area_km2 is not None:
        if not (area_km2 > 0 and seconds > 0):
            raise ValueError("the reference area and interval must be positive")
        return FlashRateUnit(float(area_km2), float(seconds), "explicit")
    if product is None:
        raise ValueError("the flash product is unknown (a flash table has no product metadata): name it "
                         f"(one of {sorted(FLASH_RATE_UNITS)}) or give the reference area and interval")
    try:
        return FLASH_RATE_UNITS[product]
    except KeyError:
        raise ValueError(f"no flash rate unit for product {product!r} (known: {sorted(FLASH_RATE_UNITS)}); "
                         "give the reference area and interval") from None


@dataclass
class Flashes:
    """Flash centroids: ``time`` as numpy datetime64[ms] (UTC), degrees, optional extras."""

    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    footprint_km2: np.ndarray | None = None
    confidence: np.ndarray | None = None
    sources: list = field(default_factory=list)
    #: key of :data:`FLASH_RATE_UNITS` the flashes came from; ``None`` for a generic table
    product: str | None = None

    def __len__(self) -> int:
        return int(self.lat.size)

    def select(self, mask) -> "Flashes":
        pick = lambda a: None if a is None else a[mask]  # noqa: E731
        return Flashes(self.time[mask], self.lat[mask], self.lon[mask],
                       pick(self.footprint_km2), pick(self.confidence), list(self.sources), self.product)

    @staticmethod
    def concatenate(parts: Sequence["Flashes"]) -> "Flashes":
        products = {p.product for p in parts}
        if len(products) > 1:
            raise ValueError("cannot combine flashes of different products: "
                             f"{sorted(str(x) for x in products)} (each has its own flash rate unit; name a CSV table's "
                             "product with csv_product / --flash-product / --product)")
        product = products.pop() if products else None
        parts = [p for p in parts if len(p)]
        if not parts:
            return Flashes(np.array([], "datetime64[ms]"), np.array([]), np.array([]), product=product)

        def cat(name):
            arrays = [getattr(p, name) for p in parts]
            if any(a is None for a in arrays):
                return None
            return np.concatenate(arrays)

        sources = [s for p in parts for s in p.sources]
        return Flashes(cat("time"), cat("lat"), cat("lon"), cat("footprint_km2"), cat("confidence"), sources, product)


def _utc64(value) -> np.datetime64:
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[ms]")
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return np.datetime64(value, "ms")


def _li_variables(ds):
    """The netCDF4 group holding the flash variables: the root or ``data``."""
    if "latitude" in ds.variables:
        return ds
    if "data" in ds.groups and "latitude" in ds.groups["data"].variables:
        return ds.groups["data"]
    raise ValueError("not an LI-2-LFL file: no latitude variable at the root or in the data group")


def read_li_lfl(path, *, min_confidence: float | None = None) -> Flashes:
    """Read one MTG LI-2-LFL NetCDF file."""
    import netCDF4

    path = Path(path)
    with netCDF4.Dataset(path) as ds:
        g = _li_variables(ds)
        g.set_auto_maskandscale(True)

        def get(name):
            if name not in g.variables:
                return None
            return np.ma.filled(np.ma.asarray(g.variables[name][:]).astype(np.float64), np.nan).ravel()

        lat, lon, seconds = get("latitude"), get("longitude"), get("flash_time")
        if seconds is None:
            raise ValueError(f"{path.name}: no flash_time variable")
        units = getattr(g.variables["flash_time"], "units", "")
        epoch = LI_EPOCH
        if "since" in units:
            epoch = datetime.fromisoformat(units.split("since", 1)[1].strip().replace("Z", "+00:00")
                                           .replace(" ", "T", 1))
            if epoch.tzinfo is None:
                epoch = epoch.replace(tzinfo=timezone.utc)
        footprint, confidence = get("flash_footprint"), get("flash_filter_confidence")
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(seconds)
    if min_confidence is not None and confidence is not None:
        ok &= np.nan_to_num(confidence, nan=-1.0) >= min_confidence
    base = np.datetime64(epoch.astimezone(timezone.utc).replace(tzinfo=None), "ms")
    time = base + np.round(seconds[ok] * 1000.0).astype("timedelta64[ms]")
    return Flashes(time, lat[ok], lon[ok],
                   None if footprint is None else footprint[ok],
                   None if confidence is None else confidence[ok],
                   [str(path)], "mtg-li-lfl")


def read_flash_csv(path, *, product: str | None = None) -> Flashes:
    """Read a flash table with ``time``, ``lat`` and ``lon`` columns (any order, extra columns ignored).

    ``time`` is ISO-8601 (``2026-02-09T13:21:04.5Z``) or seconds since 1970-01-01 UTC.  A table carries no
    product metadata: ``product`` (a key of :data:`FLASH_RATE_UNITS`) names it, else its flash rate unit has
    to be given explicitly.
    """
    if product is not None and product not in FLASH_RATE_UNITS:
        raise ValueError(f"no flash rate unit for product {product!r} (known: {sorted(FLASH_RATE_UNITS)})")
    times, lats, lons = [], [], []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower().strip(): c for c in (reader.fieldnames or [])}
        tcol = cols.get("time") or cols.get("datetime") or cols.get("timestamp")
        ycol = cols.get("lat") or cols.get("latitude")
        xcol = cols.get("lon") or cols.get("longitude")
        if not (tcol and ycol and xcol):
            raise ValueError(f"{path}: needs time, lat and lon columns, found {reader.fieldnames}")
        for row in reader:
            text = row[tcol].strip()
            try:
                t = np.datetime64(int(round(float(text) * 1000.0)), "ms")
            except ValueError:
                t = _utc64(text)
            times.append(t)
            lats.append(float(row[ycol]))
            lons.append(float(row[xcol]))
    return Flashes(np.array(times, "datetime64[ms]"), np.array(lats), np.array(lons), sources=[str(path)],
                   product=product)


def read_flashes(paths: Iterable, *, min_confidence: float | None = None,
                 csv_product: str | None = None) -> Flashes:
    """Read LI-2-LFL NetCDF (``.nc``) and flash CSV files into one set (``csv_product`` names the tables)."""
    parts = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() in (".nc", ".nc4", ".netcdf"):
            parts.append(read_li_lfl(p, min_confidence=min_confidence))
        else:
            parts.append(read_flash_csv(p, product=csv_product))
    return Flashes.concatenate(parts)


# --------------------------------------------------------------------------- gridding
def _unit_vectors(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


@dataclass
class WrfGrid:
    """A WRF mass grid: XLAT/XLONG centres (ny, nx) and the spacing in metres."""

    lat: np.ndarray
    lon: np.ndarray
    dx_m: float
    dy_m: float
    source: str = ""

    @classmethod
    def from_wrf(cls, path) -> "WrfGrid":
        """From any wrfinput/wrfout/geo_em file with XLAT/XLONG (or XLAT_M/XLONG_M) and DX/DY."""
        import netCDF4

        with netCDF4.Dataset(path) as ds:
            names = ("XLAT", "XLONG") if "XLAT" in ds.variables else ("XLAT_M", "XLONG_M")
            lat = np.asarray(ds.variables[names[0]][0] if ds.variables[names[0]].ndim == 3
                             else ds.variables[names[0]][:], dtype=np.float64)
            lon = np.asarray(ds.variables[names[1]][0] if ds.variables[names[1]].ndim == 3
                             else ds.variables[names[1]][:], dtype=np.float64)
            return cls(lat, lon, float(ds.getncattr("DX")), float(ds.getncattr("DY")), str(path))

    @property
    def shape(self):
        return self.lat.shape

    @property
    def cell_area_km2(self) -> float:
        return self.dx_m * self.dy_m / 1.0e6


def cell_index(grid: WrfGrid, lat, lon):
    """(j, i) of the mass cell containing each point; -1 outside the grid.

    Nearest mass centre on the sphere, kept when within half a cell diagonal
    (map factors near 1 on a regional Lambert grid make that the cell).
    """
    from scipy.spatial import cKDTree

    ny, nx = grid.shape
    tree = cKDTree(_unit_vectors(grid.lat.ravel(), grid.lon.ravel()))
    dist, flat = tree.query(_unit_vectors(np.asarray(lat), np.asarray(lon)))
    limit = 0.5 * np.hypot(grid.dx_m, grid.dy_m) * 1.05 / _EARTH_RADIUS_M
    inside = dist <= limit
    j = np.where(inside, flat // nx, -1)
    i = np.where(inside, flat % nx, -1)
    # the outermost row/column centre also catches points beyond the edge
    edge = inside & ((j == 0) | (j == ny - 1) | (i == 0) | (i == nx - 1))
    if edge.any():
        half = 0.5 * min(grid.dx_m, grid.dy_m) * 1.05 / _EARTH_RADIUS_M
        far = edge & (dist > half)
        j[far], i[far] = -1, -1
    return j.astype(np.int64), i.astype(np.int64)


@dataclass
class LightningGrid:
    """Flash count per mass cell over ``[start, end)``.

    ``count`` is the raw count in each cell; ``rate`` is the count the
    nudging reads: block-aggregated when ``aggregate > 1`` and expressed per
    ``reference_area_km2`` and per ``reference_seconds``.
    """

    count: np.ndarray
    rate: np.ndarray
    start: np.datetime64
    end: np.datetime64
    aggregate: int
    reference_area_km2: float
    reference_seconds: float
    grid_source: str
    flashes_in_window: int
    flashes_on_grid: int
    sources: list
    unit_basis: str = ""

    def write(self, path) -> Path:
        import netCDF4

        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".part")
        with netCDF4.Dataset(tmp, "w") as ds:
            ny, nx = self.count.shape
            ds.createDimension("south_north", ny)
            ds.createDimension("west_east", nx)
            v = ds.createVariable("flash_count", "i4", ("south_north", "west_east"))
            v[:] = self.count
            v.long_name = "flashes per mass cell in the window"
            v = ds.createVariable("flash_rate", "f8", ("south_north", "west_east"))
            v[:] = self.rate
            v.long_name = "flashes per reference area per reference interval"
            ds.schema = SCHEMA
            ds.window_start = str(self.start) + "Z"
            ds.window_end = str(self.end) + "Z"
            ds.aggregate = int(self.aggregate)
            ds.reference_area_km2 = float(self.reference_area_km2)
            ds.reference_seconds = float(self.reference_seconds)
            ds.grid_source = self.grid_source
            ds.unit_basis = self.unit_basis
            ds.flashes_in_window = int(self.flashes_in_window)
            ds.flashes_on_grid = int(self.flashes_on_grid)
            ds.sources = json.dumps([str(s) for s in self.sources])
        tmp.replace(path)
        return path

    @classmethod
    def read(cls, path) -> "LightningGrid":
        import netCDF4

        with netCDF4.Dataset(path) as ds:
            if getattr(ds, "schema", "") != SCHEMA:
                raise ValueError(f"{path}: not a {SCHEMA} file")
            return cls(np.asarray(ds["flash_count"][:]), np.asarray(ds["flash_rate"][:], dtype=np.float64),
                       np.datetime64(ds.window_start.rstrip("Z"), "ms"),
                       np.datetime64(ds.window_end.rstrip("Z"), "ms"),
                       int(ds.aggregate), float(ds.reference_area_km2), float(ds.reference_seconds),
                       ds.grid_source, int(ds.flashes_in_window), int(ds.flashes_on_grid),
                       json.loads(ds.sources), getattr(ds, "unit_basis", ""))


def block_aggregate(count: np.ndarray, aggregate: int) -> np.ndarray:
    """Sum over ``aggregate`` x ``aggregate`` blocks (anchored at (0, 0)) and spread the sum back to each cell."""
    if aggregate <= 1:
        return count.astype(np.float64)
    ny, nx = count.shape
    by, bx = -(-ny // aggregate), -(-nx // aggregate)
    padded = np.zeros((by * aggregate, bx * aggregate))
    padded[:ny, :nx] = count
    sums = padded.reshape(by, aggregate, bx, aggregate).sum(axis=(1, 3))
    return np.repeat(np.repeat(sums, aggregate, axis=0), aggregate, axis=1)[:ny, :nx]


def grid_flashes(flashes: Flashes, grid: WrfGrid, start, end, *, aggregate: int = 1,
                 reference_area_km2: float | None = None, reference_seconds: float | None = None,
                 unit_product: str | None = None) -> LightningGrid:
    """Count flashes per cell of ``grid`` in ``[start, end)``.

    ``rate`` is the (block-aggregated) count scaled to flashes per ``reference_area_km2`` per
    ``reference_seconds``.  With neither given the unit is the product's (:data:`FLASH_RATE_UNITS`):
    ``unit_product`` if set, else the product the flashes were read from.  A product with no registered
    unit, or a generic table, is refused by name (see :func:`resolve_flash_unit`).
    """
    unit = resolve_flash_unit(unit_product or flashes.product, reference_area_km2, reference_seconds)
    reference_area_km2, reference_seconds = unit.area_km2, unit.seconds
    start, end = _utc64(start), _utc64(end)
    if not end > start:
        raise ValueError("the lightning window must have end > start")
    if aggregate < 1:
        raise ValueError("aggregate must be a positive whole number of cells")
    in_window = (flashes.time >= start) & (flashes.time < end)
    sel = flashes.select(in_window)
    j, i = cell_index(grid, sel.lat, sel.lon)
    on = j >= 0
    count = np.zeros(grid.shape, dtype=np.int64)
    np.add.at(count, (j[on], i[on]), 1)
    summed = block_aggregate(count, aggregate)
    area = grid.cell_area_km2 * aggregate * aggregate
    seconds = (end - start) / np.timedelta64(1, "s")
    rate = summed * (reference_area_km2 / area) * (reference_seconds / seconds)
    return LightningGrid(count, rate, start, end, aggregate, reference_area_km2, reference_seconds,
                         grid.source, int(in_window.sum()), int(on.sum()), list(flashes.sources), unit.basis)


# --------------------------------------------------------------------------- CLI
def _main(args) -> int:
    import glob
    import sys

    paths = sorted({p for pattern in args.flashes for p in glob.glob(pattern)})
    if not paths:
        print("woof obs lightning: no flash files match", file=sys.stderr)
        return 2
    try:
        flashes = read_flashes(paths, min_confidence=args.min_confidence, csv_product=args.product)
        grid = WrfGrid.from_wrf(args.grid)
        out = grid_flashes(flashes, grid, args.start, args.end, aggregate=args.aggregate,
                           reference_area_km2=args.reference_area_km2,
                           reference_seconds=args.reference_seconds)
    except ValueError as exc:
        print(f"woof obs lightning: {exc}", file=sys.stderr)
        return 2
    out.write(args.out)
    print(json.dumps({"schema": SCHEMA, "out": str(args.out), "files": len(paths),
                      "flashes_read": len(flashes), "flashes_in_window": out.flashes_in_window,
                      "flashes_on_grid": out.flashes_on_grid, "lit_cells": int((out.count > 0).sum()),
                      "max_rate": float(out.rate.max(initial=0.0))}))
    return 0


def register_cli(sub) -> None:
    p = sub.add_parser(
        "lightning",
        help="grid lightning flashes (MTG LI-2-LFL NetCDF or time,lat,lon CSV) onto a WRF grid "
             "for one window (gpuwm-obs.lightning-grid.v1; EXPERIMENTAL)")
    p.add_argument("--flashes", action="append", required=True,
                   help="flash file or glob (LI-2-LFL .nc, or CSV); repeatable")
    p.add_argument("--grid", required=True, type=Path,
                   help="a wrfinput/wrfout/geo_em file giving the mass grid (XLAT, XLONG, DX, DY)")
    p.add_argument("--start", required=True, help="window start, UTC (e.g. 2026-02-09T12:50Z)")
    p.add_argument("--end", required=True, help="window end, UTC, exclusive")
    p.add_argument("--aggregate", type=int, default=1,
                   help="sum over NxN-cell blocks and spread back (Fierro: a 9 km lightning grid on a 3 km nest is 3)")
    p.add_argument("--product", default=None, choices=sorted(FLASH_RATE_UNITS),
                   help="the product a CSV flash table comes from (LI-2-LFL files name themselves); "
                        "its flash rate unit is used unless the reference area and interval are given")
    p.add_argument("--reference-area-km2", type=float, default=None,
                   help="flash rate per this area; default: the product's unit (give both or neither)")
    p.add_argument("--reference-seconds", type=float, default=None,
                   help="flash rate per this time; default: the product's unit")
    p.add_argument("--min-confidence", type=float, default=None,
                   help="drop LI flashes whose flash_filter_confidence is below this")
    p.add_argument("--out", required=True, type=Path, help="the file to write the gridded flash rates to")
    p.set_defaults(func=_main)
