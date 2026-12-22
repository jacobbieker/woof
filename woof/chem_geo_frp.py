"""Geostationary hourly fire radiative power as the fire diurnal cycle (opt-in).

Under ``fire_diurnal_profile = "geo_frp"`` the default ``trailing_24h_dcycle``
fire timing (woof.core.chem_fire) keeps its source's daily total (GBBEPx's
daily mean, or the trailing 24 h mean of an hourly source) and only changes
HOW that total is spread over the hours of the day: instead of the fixed
local-solar curve (:func:`woof.core.chem_fire.diurnal_factor`), each fire's
hourly profile is the shape of the fire radiative power geostationary
imagers saw over the same 24 h window.  The same profile scales the hourly
FRP the Freitas plume rise sees, so a fire seen peaking at 21 UTC lofts its
smoke at 21 UTC.

The profile (:func:`build_profiles`), per shape cell of the fire grid
(``shape_cell_deg``, :data:`SOURCES_PATH`):

* Hourly FRP of one satellite: each scan's summed pixel FRP in the cell,
  averaged over the scans present in the UTC hour (so a missing 10-minute
  scan does not read as a quieter fire).
* Overlap: among the loaded satellites that see the cell's centre within
  ``view_zenith_max_deg``, the one with the smallest view zenith that meets
  the detection thresholds is chosen; satellites are never blended or
  summed, so no FRP is counted twice where disks overlap.
* Thresholds: at least ``min_detections`` fire pixels in at least
  ``min_detection_hours`` distinct hours (clouds and missed detections make
  thin evidence); a cell short of them borrows its 3 x 3 neighbourhood
  (wrapping across the date line) before giving up.
* Missing scans: hours with no scan of the chosen satellite are filled by
  linear interpolation on the 24 h circle; more than ``max_missing_hours``
  and the solar curve is kept.
* Normalisation: profile = hourly FRP / its 24 h mean, so its mean is
  exactly one and the 24 hourly emissions sum to the daily total.

The profile is indexed by UTC hour of day (the window is 24 consecutive
hours, so each hour of day appears once), which carries it across day
boundaries for any forecast length, as the solar curve is.

``"geo_frp_seen"`` (opt-in) separates "seen, no fire" from "not seen".
Without it a scanned hour with no detection is zero fire, also when cloud
hid the cell.  Each FDC scan's Mask sorts the cell's pixels into seen (fire
classes and processed no-fire), excluded (off the disk, beyond the block-out
zenith, water and other land cover the algorithm never processes) and not
seen (cloud, glint or solar block, missing input, no background, errors).
The fill rule: an hour is unseen when the satellite has no fire in the cell
and saw less than ``min_seen_fraction`` of its processable pixels (or had no
scan); it takes the solar curve's value times the ratio of observed FRP to
the solar curve over the seen hours.  Fewer than ``min_seen_hours`` seen
hours and the solar curve is kept (code 8).  The filled share of hours and
the hidden share of pixels are reported.  Sources without a quality mask
(the account list products) cannot say what they did not see; their scanned
hours count as seen, and the report says how many cells that is.

Every fire cell records which profile it used (:data:`CODES`, written to
history as ``FIRE_DCYCLE``).  Sources: GOES-East and GOES-West ABI FDC from
NOAA's public buckets (no account); MTG FCI (LSA SAF FRP-PIXEL), Himawari AHI
(JAXA WLF) and GK-2A AMI (NMSC) need accounts, so they are read only from
files the user places under ``<chem-sources cache>/geo-frp/<source>/``, and
are refused by name (:class:`GeoFrpRefused`) when absent; the cells only
they would cover keep the solar curve (code 7).
"""
from __future__ import annotations

import csv
import json
import re
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

SOURCES_PATH = Path(__file__).resolve().parent / "data/chem/fire/geo_frp_sources.json"

#: ``fire_diurnal_profile`` values: the default solar curve, or the
#: geostationary FRP shape where it is available.
PROFILE_CHOICES = ("solar", "geo_frp", "geo_frp_seen")
#: The choices that read geostationary FRP.
GEO_CHOICES = ("geo_frp", "geo_frp_seen")

#: FIRE_DCYCLE codes of a fire cell (0: no fire).  10 + i: the geostationary
#: profile of source i of :data:`SOURCES_PATH` (10 goes-east, 11 goes-west,
#: 12 mtg-fci, 13 himawari, 14 gk2a).
CODES = {
    0: "no fire",
    1: "solar curve (fire_diurnal_profile = solar)",
    3: "solar curve: no geostationary source covers the cell",
    4: "solar curve: seen only beyond the view-zenith cut",
    5: "solar curve: too many hours without a scan",
    6: "solar curve: too few fire detections",
    7: "solar curve: the covering source is refused (account files absent) or failed",
    8: "solar curve: cloud or another blockage hid the cell in too many hours (geo_frp_seen)",
}
GEO_CODE = 10


class GeoFrpRefused(RuntimeError):
    """A geostationary FRP source cannot be read; the message names why."""


@lru_cache(maxsize=1)
def sources_table() -> dict:
    return json.loads(SOURCES_PATH.read_text())


def source_names() -> tuple[str, ...]:
    return tuple(s["name"] for s in sources_table()["sources"])


def _source(name: str) -> dict:
    for spec in sources_table()["sources"]:
        if spec["name"] == name:
            return spec
    raise GeoFrpRefused(f"{name!r} is not a geostationary FRP source; known: {', '.join(source_names())}")


def wrap_longitude(lon):
    """Longitude in [-180, 180): 190 and -170 are one place."""
    return np.mod(np.asarray(lon, dtype=np.float64) + 180.0, 360.0) - 180.0


def view_zenith(lat, lon, sub_longitude):
    """View zenith (degrees) of ground points from a geostationary satellite;
    above 90 behind the limb (woof.obs.imager_scene.geostationary_view)."""
    from woof.obs.imager_scene import geostationary_view

    zenith, _azimuth, _scan = geostationary_view(np.asarray(lat, np.float64),
                                                 wrap_longitude(lon), float(sub_longitude))
    return np.asarray(zenith, dtype=np.float64)


# --------------------------------------------------------------------- scans
@dataclass
class Scan:
    """One geostationary scan's fire pixels: positions (deg) and FRP (MW)."""

    time: datetime
    latitude: np.ndarray
    longitude: np.ndarray
    frp: np.ndarray
    #: The satellite's sub-point longitude from the file, when it names one.
    sub_longitude: float | None = None


@dataclass
class SatelliteWindow:
    """One satellite's scans over a 24 h window (UTC hours ``hours``)."""

    name: str
    sub_longitude: float
    hours: tuple
    scans: list = field(default_factory=list)
    #: Scans per hour of ``hours`` (a scan that was read, fires or not).
    scan_counts: np.ndarray | None = None

    #: Per hour of ``hours``: ``(cells, seen, unseen)`` pixel counts by shape
    #: cell (:func:`scan_coverage`), or None where no quality mask was read.
    coverage: list | None = None

    def __post_init__(self):
        if self.coverage is None:
            self.coverage = [None] * len(self.hours)
        if self.scan_counts is None:
            self.scan_counts = np.zeros(len(self.hours), dtype=np.int64)


def _hour_index(hours):
    return {h: i for i, h in enumerate(hours)}


def window_hours(newest: datetime) -> tuple:
    """The 24 UTC hours ending with (and including) ``newest``."""
    newest = newest.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return tuple(newest - timedelta(hours=23 - i) for i in range(24))


def add_scan(window: SatelliteWindow, scan: Scan) -> None:
    """Count ``scan`` in its hour of ``window`` (scans outside it are ignored)."""
    hour = scan.time.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    index = _hour_index(window.hours).get(hour)
    if index is None:
        return
    window.scans.append(scan)
    window.scan_counts[index] += 1


# --------------------------------------------------------------------- grid
@dataclass(frozen=True)
class ShapeGrid:
    deg: float

    @property
    def nlat(self):
        return int(round(180.0 / self.deg))

    @property
    def nlon(self):
        return int(round(360.0 / self.deg))

    def index(self, lat, lon):
        """Shape-cell (row, column) of points; longitudes wrap, so the cells
        either side of the date line are columns nlon - 1 and 0."""
        lat = np.asarray(lat, dtype=np.float64)
        row = np.clip(np.floor((lat + 90.0) / self.deg).astype(np.int64), 0, self.nlat - 1)
        col = np.floor((wrap_longitude(lon) + 180.0) / self.deg).astype(np.int64) % self.nlon
        return row, col

    def centre(self, row, col):
        return (-90.0 + (np.asarray(row) + 0.5) * self.deg,
                -180.0 + (np.asarray(col) + 0.5) * self.deg)

    def neighbourhood(self, row, col):
        """The 3 x 3 cells about (row, col): columns wrap across the date
        line, rows stop at the poles."""
        return [(r, (col + dc) % self.nlon) for r in range(max(row - 1, 0), min(row + 1, self.nlat - 1) + 1)
                for dc in (-1, 0, 1)]


def hourly_cell_frp(window: SatelliteWindow, grid: ShapeGrid):
    """``({cell: summed FRP per hour (24,)}, {cell: detections}, {cell: hours with fire})``.

    The per-hour value is the sum over the hour's scans of the cell's pixel
    FRP; dividing by the hour's scan count (:func:`_profile`) makes it the
    hour's mean scan FRP."""
    index = _hour_index(window.hours)
    sums, counts, hours_seen = {}, {}, {}
    for scan in window.scans:
        if scan.frp.size == 0:
            continue
        h = index[scan.time.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)]
        keep = (np.isfinite(scan.frp) & (scan.frp > 0) & np.isfinite(scan.latitude)
                & np.isfinite(scan.longitude))
        rows, cols = grid.index(scan.latitude[keep], scan.longitude[keep])
        for r, c, p in zip(rows, cols, scan.frp[keep]):
            cell = (int(r), int(c))
            if cell not in sums:
                sums[cell] = np.zeros(len(window.hours), dtype=np.float64)
                counts[cell] = 0
                hours_seen[cell] = set()
            sums[cell][h] += float(p)
            counts[cell] += 1
            hours_seen[cell].add(h)
    return sums, counts, {c: len(v) for c, v in hours_seen.items()}


# --------------------------------------------------------------------- what was seen
def pack_coverage(seen, unseen):
    """Dense per-cell pixel counts (nlat * nlon) as sorted ``(cells, seen, unseen)``."""
    cells = np.flatnonzero(seen + unseen)
    return cells, seen[cells], unseen[cells]


def cell_pixels(window: SatelliteWindow, grid: ShapeGrid, cells):
    """``(seen, unseen)`` pixel counts per hour (24,) summed over ``cells``,
    or None when the window read no quality mask."""
    if all(c is None for c in window.coverage):
        return None
    wanted = np.asarray([r * grid.nlon + c for r, c in cells], dtype=np.int64)
    seen, unseen = np.zeros(len(window.hours), np.int64), np.zeros(len(window.hours), np.int64)
    for h, packed in enumerate(window.coverage):
        if packed is None or not packed[0].size:
            continue
        held, s, u = packed
        at = np.minimum(np.searchsorted(held, wanted), held.size - 1)
        found = at[held[at] == wanted]
        seen[h], unseen[h] = s[found].sum(), u[found].sum()
    return seen, unseen


@lru_cache(maxsize=4)
def _fixed_grid_cells(x_bytes, y_bytes, origin, height, semi_major, semi_minor, deg):
    """Shape-cell number (row * nlon + column) of every fixed-grid pixel, -1 off the earth."""
    from woof.obs.geo_icechunk import fixed_grid_points

    x, y = np.frombuffer(x_bytes), np.frombuffer(y_bytes)
    grid = ShapeGrid(deg)
    out = np.full((y.size, x.size), -1, dtype=np.int32)
    for first in range(0, y.size, 256):
        gx, gy = np.meshgrid(x, y[first:first + 256])
        lat, lon = fixed_grid_points(gx, gy, origin, height, semi_major, semi_minor)
        on = np.isfinite(lat) & np.isfinite(lon)
        rows, cols = grid.index(lat[on], lon[on])
        out[first:first + 256][on] = rows * grid.nlon + cols
    out.setflags(write=False)
    return out


def scan_coverage(mask, cells, spec, size):
    """Dense ``(seen, unseen)`` pixel counts per shape cell from one FDC Mask."""
    seen = np.isin(mask, np.asarray(spec["seen_mask_codes"]))
    unseen = ~seen & ~np.isin(mask, np.asarray(spec["excluded_mask_codes"]))
    on = cells >= 0
    return (np.bincount(cells[seen & on], minlength=size), np.bincount(cells[unseen & on], minlength=size))


def _fill_cyclic(values, missing):
    """Linear interpolation of ``values`` over ``missing`` on the 24 h circle."""
    n = len(values)
    good = np.flatnonzero(~missing)
    out = values.copy()
    for k in np.flatnonzero(missing):
        before = good[good < k]
        after = good[good > k]
        lo = before[-1] if before.size else good[-1] - n
        hi = after[0] if after.size else good[0] + n
        w = (k - lo) / (hi - lo)
        out[k] = (1.0 - w) * values[lo % n] + w * values[hi % n]
    return out


def _profile(total, detections, hours_with_fire, scan_counts, params):
    """``(profile or None, failure code)`` of one cell's hourly FRP sums."""
    missing = scan_counts == 0
    if detections < params["min_detections"] or hours_with_fire < params["min_detection_hours"]:
        return None, 6
    if missing.sum() > params["max_missing_hours"]:
        return None, 5
    mean_frp = np.divide(total, scan_counts, out=np.zeros_like(total), where=~missing)
    if missing.any():
        mean_frp = _fill_cyclic(mean_frp, missing)
    level = mean_frp.mean()
    if not level > 0:
        return None, 6
    return mean_frp / level, 0


def _profile_seen(total, detections, hours_with_fire, scan_counts, params, pixels, solar):
    """``(profile or None, failure code, hours filled)`` under ``geo_frp_seen``:
    :func:`_profile`'s thresholds, with the unseen hours filled from ``solar``
    (the solar curve on the window's hours) scaled to the seen ones."""
    missing = scan_counts == 0
    if detections < params["min_detections"] or hours_with_fire < params["min_detection_hours"]:
        return None, 6, 0
    if missing.sum() > params["max_missing_hours"]:
        return None, 5, 0
    hidden = np.zeros_like(missing)
    if pixels is not None:
        seen, unseen = pixels
        hidden = seen < params["min_seen_fraction"] * (seen + unseen)
        hidden |= seen + unseen == 0
    filled = missing | (hidden & (total == 0))
    if (~filled).sum() < params["min_seen_hours"]:
        return None, 8, int(filled.sum())
    mean_frp = np.divide(total, scan_counts, out=np.zeros_like(total), where=~missing)
    solar = np.asarray(solar, dtype=np.float64)
    mean_frp[filled] = solar[filled] * (mean_frp[~filled].sum() / solar[~filled].sum())
    level = mean_frp.mean()
    if not level > 0:
        return None, 6, int(filled.sum())
    return mean_frp / level, 0, int(filled.sum())


@dataclass
class Profiles:
    """Profiles per shape cell, and why the others fell back."""

    grid: ShapeGrid
    hours: tuple
    #: (row, col) -> (profile (24,) indexed like ``hours``, satellite index)
    chosen: dict = field(default_factory=dict)
    #: (row, col) -> failure code (3..8)
    fallback: dict = field(default_factory=dict)
    #: ``geo_frp_seen``: (row, col) with a profile -> (hours filled, seen
    #: pixels, unseen pixels), the pixel counts None without a quality mask.
    unseen: dict = field(default_factory=dict)

    def by_hour_of_day(self, profile):
        """``profile`` re-indexed by UTC hour of day (0..23)."""
        out = np.empty(24, dtype=np.float64)
        for value, hour in zip(profile, self.hours):
            out[hour.hour] = value
        return out


def build_profiles(windows, cells, *, refused=(), params=None, solar=None):
    """Profiles for the shape ``cells`` (an iterable of (row, col)).

    ``windows`` maps source name to its :class:`SatelliteWindow` (one per
    loaded source); ``refused`` names sources that would have been used but
    could not be read, so a cell only they cover says so (code 7).  ``solar``
    (longitude -> the solar curve on the window's hours) selects the
    ``geo_frp_seen`` treatment of unseen hours; None is ``geo_frp``."""
    table = sources_table()
    params = dict({k: table[k] for k in ("shape_cell_deg", "view_zenith_max_deg", "min_detections",
                                         "min_detection_hours", "max_missing_hours",
                                         "min_seen_fraction", "min_seen_hours")}, **(params or {}))
    grid = ShapeGrid(float(params["shape_cell_deg"]))
    names = source_names()
    hours = next(iter(windows.values())).hours if windows else ()
    for w in windows.values():
        if w.hours != hours:
            raise ValueError("every satellite window must cover the same 24 hours; mixing windows would shift the profile")
    stats = {name: hourly_cell_frp(w, grid) for name, w in windows.items()}
    result = Profiles(grid, hours)
    cut = float(params["view_zenith_max_deg"])
    for cell in cells:
        lat, lon = grid.centre(*cell)
        zen = {name: float(view_zenith(lat, lon, w.sub_longitude)) for name, w in windows.items()}
        candidates = sorted((z, name) for name, z in zen.items() if z <= cut)
        if not candidates:
            covered_by_refused = any(float(view_zenith(lat, lon, _source(n)["nominal_sub_longitude"])) <= cut
                                     for n in refused)
            if covered_by_refused:
                result.fallback[cell] = 7
            elif any(z < 90.0 for z in zen.values()):
                result.fallback[cell] = 4
            else:
                result.fallback[cell] = 3
            continue
        failure = None
        for _z, name in candidates:
            sums, counts, seen = stats[name]
            scan_counts = windows[name].scan_counts
            def shape(total, detections, with_fire, near):
                if solar is None:
                    return (*_profile(total, detections, with_fire, scan_counts, params), 0, None)
                pixels = cell_pixels(windows[name], grid, near)
                return (*_profile_seen(total, detections, with_fire, scan_counts, params, pixels,
                                       solar(lon)), pixels)

            profile, code, filled, pixels = shape(sums.get(cell, np.zeros(len(hours))), counts.get(cell, 0),
                                                  seen.get(cell, 0), [cell])
            if profile is None and code == 6:
                # Borrow the 3 x 3 neighbourhood (a fire on a cell edge, or
                # pixels displaced by parallax): its summed FRP and
                # detections, hours with fire counted over the union.
                near = grid.neighbourhood(*cell)
                total = sum((sums[c] for c in near if c in sums), np.zeros(len(hours)))
                detections = sum(counts.get(c, 0) for c in near)
                with_fire = int(np.count_nonzero(total > 0))
                profile, code, filled, pixels = shape(total, detections, with_fire, near)
            if profile is not None:
                result.chosen[cell] = (profile, names.index(name))
                if solar is not None:
                    result.unseen[cell] = (filled, *((None, None) if pixels is None else
                                                     (int(pixels[0].sum()), int(pixels[1].sum()))))
                break
            failure = code if failure is None else min(failure, code)
        else:
            result.fallback[cell] = failure
    return result


# --------------------------------------------------------------------- planes
def model_planes(profiles: Profiles | None, latitude, longitude, fire_mask, *, mode="geo_frp"):
    """``(index, table, code)`` on the model grid.

    ``index`` (int32, ny x nx): row of ``table`` ((n, 24) float32, by UTC hour
    of day) a fire cell takes its profile from, -1 for the solar curve.
    ``code``: the cell's FIRE_DCYCLE code (:data:`CODES`)."""
    shape = np.shape(latitude)
    index = np.full(shape, -1, dtype=np.int32)
    code = np.zeros(shape, dtype=np.int32)
    fire = np.asarray(fire_mask, dtype=bool)
    if mode not in GEO_CHOICES or profiles is None:
        code[fire] = 1
        return index, np.zeros((0, 24), np.float32), code
    rows, cols = profiles.grid.index(np.asarray(latitude)[fire], np.asarray(longitude)[fire])
    table, slot = [], {}
    flat_index = np.full(rows.shape, -1, dtype=np.int32)
    flat_code = np.zeros(rows.shape, dtype=np.int32)
    for k, cell in enumerate(zip(rows.tolist(), cols.tolist())):
        if cell in profiles.chosen:
            if cell not in slot:
                profile, sat = profiles.chosen[cell]
                hourly = profiles.by_hour_of_day(profile)
                # float32 renormalised so the 24 stored values themselves
                # average one (the daily total kept to float32 rounding).
                hourly32 = hourly.astype(np.float32)
                hourly32 = (hourly32 / np.float32(hourly32.astype(np.float64).mean())).astype(np.float32)
                slot[cell] = (len(table), GEO_CODE + sat)
                table.append(hourly32)
            flat_index[k], flat_code[k] = slot[cell]
        else:
            flat_code[k] = profiles.fallback.get(cell, 3)
    index[fire] = flat_index
    code[fire] = flat_code
    return index, (np.stack(table) if table else np.zeros((0, 24), np.float32)), code


def summarize(code) -> dict:
    """Fire cells per FIRE_DCYCLE code, named."""
    values, counts = np.unique(np.asarray(code), return_counts=True)
    names = source_names()
    out = {}
    for v, n in zip(values.tolist(), counts.tolist()):
        if v == 0:
            continue
        label = f"geo:{names[v - GEO_CODE]}" if v >= GEO_CODE else CODES[v]
        out[label] = int(n)
    return out


def unseen_report(profiles: Profiles) -> dict:
    """What ``geo_frp_seen`` did not see, over the shape cells with a geostationary profile."""
    held = list(profiles.unseen.values())
    masked = [h for h in held if h[1] is not None]
    pixels = sum(s + u for _f, s, u in masked)
    return {"shape_cells": len(held),
            "hours_filled_fraction": round(sum(h[0] for h in held) / (24 * len(held)), 4) if held else None,
            "pixels_unseen_fraction": round(sum(u for _f, _s, u in masked) / pixels, 4) if pixels else None,
            "shape_cells_without_quality_mask": len(held) - len(masked)}


# --------------------------------------------------------------------- readers
def _platform(spec, hour):
    for platform in spec["platforms"]:
        start = datetime.fromisoformat(platform.get("from", "1970-01-01T00:00:00+00:00"))
        end = datetime.fromisoformat(platform.get("until", "9999-01-01T00:00:00+00:00"))
        if start <= hour < end:
            return platform
    raise GeoFrpRefused(f"{spec['name']}: no platform serves {hour:%Y-%m-%d %H} UTC")


def read_goes_fdc(path, spec=None, *, coverage=None) -> Scan:
    """Fire pixels of one ABI-L2-FDC file (Mask in the fire classes, Power > 0).

    ``coverage`` (a ``[seen, unseen]`` pair of dense per-cell counts, or an
    empty list) has this scan's :func:`scan_coverage` added to it."""
    from woof import netcdf_bridge
    from woof.obs.geo_icechunk import fixed_grid_points

    spec = spec or _source("goes-east")
    with netcdf_bridge.open_dataset(path) as ds:
        for name in ("Mask", "Power", "x", "y", "t", "goes_imager_projection"):
            if name not in ds.variables:
                raise GeoFrpRefused(f"{Path(path).name}: not an ABI FDC file, it lacks {name!r}")
        mask_var = ds.variables["Mask"]
        mask_var.set_auto_mask(False)
        mask = np.asarray(mask_var[:])
        power_var = ds.variables["Power"]
        power_var.set_auto_mask(False)
        power = np.asarray(power_var[:], dtype=np.float64)
        if getattr(power_var, "units", "MW") != "MW":
            raise GeoFrpRefused(f"{Path(path).name}: Power is in {power_var.units!r}, not MW")
        fire = np.isin(mask, np.asarray(spec["fire_mask_codes"])) & np.isfinite(power) & (power > 0)
        rows, cols = np.nonzero(fire)
        x = np.asarray(ds.variables["x"][:], dtype=np.float64)
        y = np.asarray(ds.variables["y"][:], dtype=np.float64)
        proj = ds.variables["goes_imager_projection"]
        lat, lon = fixed_grid_points(x[cols], y[rows], float(proj.getncattr("longitude_of_projection_origin")),
                                     float(proj.getncattr("perspective_point_height")),
                                     float(proj.getncattr("semi_major_axis")),
                                     float(proj.getncattr("semi_minor_axis")))
        t = float(np.asarray(ds.variables["t"][:]).reshape(-1)[0])
        when = datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(seconds=t)
        sub = float(proj.getncattr("longitude_of_projection_origin"))
        if coverage is not None:
            deg = float(sources_table()["shape_cell_deg"])
            grid = ShapeGrid(deg)
            cells = _fixed_grid_cells(x.tobytes(), y.tobytes(), sub,
                                      float(proj.getncattr("perspective_point_height")),
                                      float(proj.getncattr("semi_major_axis")),
                                      float(proj.getncattr("semi_minor_axis")), deg)
            counted = scan_coverage(mask, cells, spec, grid.nlat * grid.nlon)
            coverage[:] = [a + b for a, b in zip(coverage, counted)] if coverage else list(counted)
        # A dataset and its variables reference each other, so the decoded
        # full-disk arrays would wait for a collection: 450 MB a scan, 144 a day.
        ds.variables.clear()
    return Scan(when, lat, lon, power[rows, cols], sub)


def read_detection_netcdf(path, spec) -> Scan:
    """A list product (one fire pixel per entry): the row's latitude,
    longitude and FRP variables; time from the file name."""
    from woof import netcdf_bridge

    names = spec["variables"]
    with netcdf_bridge.open_dataset(path) as ds:
        lacking = [v for v in names.values() if v not in ds.variables]
        if lacking:
            raise GeoFrpRefused(f"{spec['name']}: {Path(path).name} lacks {', '.join(map(repr, lacking))}; "
                                "the product's variable names differ from the documented ones this reader was written to")
        values = {k: np.asarray(ds.variables[v][:], dtype=np.float64).reshape(-1) for k, v in names.items()}
    return Scan(_file_time(path, spec), values["latitude"], values["longitude"], values["frp"])


def read_detection_csv(path, spec) -> Scan:
    """A CSV list product: columns matched case-insensitively by prefix."""
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        lines = [line for line in handle if line.strip()]
    if not lines:
        return Scan(_file_time(path, spec), np.zeros(0), np.zeros(0), np.zeros(0))
    reader = csv.reader(lines)
    header = [h.strip().lstrip("#").strip().lower() for h in next(reader)]
    where = {}
    for key, prefix in spec["columns"].items():
        hits = [i for i, h in enumerate(header) if h.startswith(prefix.lower())]
        if not hits:
            raise GeoFrpRefused(f"{spec['name']}: {Path(path).name} has no {prefix!r} column (header {header}); "
                                "the product's columns differ from the documented ones this reader was written to")
        where[key] = hits[0]
    data = {k: [] for k in where}
    for row in reader:
        try:
            parsed = {k: float(row[i]) for k, i in where.items()}
        except (ValueError, IndexError):
            continue
        for k, v in parsed.items():
            data[k].append(v)
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
    return Scan(_file_time(path, spec), arr["latitude"], arr["longitude"], arr["frp"])


def _file_time(path, spec):
    rule = spec["file_time"]
    match = re.search(rule["regex"], Path(path).name)
    if not match:
        raise GeoFrpRefused(f"{spec['name']}: {Path(path).name} carries no scan time matching {rule['regex']!r}")
    return datetime.strptime(match.group("stamp"), rule["format"]).replace(tzinfo=timezone.utc)


def account_directory(spec, root=None) -> Path:
    """Where the user's downloaded files of an account source live:
    ``<chem-sources cache>/geo-frp/<source>`` (woof.chem_emission_frames.
    source_cache_dir, i.e. ``$WOOF_CHEM_SOURCE_CACHE`` or ~/.woof/chem-sources)."""
    if root is not None:
        return Path(root) / spec["directory"]
    from woof.chem_emission_frames import source_cache_dir
    return source_cache_dir(spec["directory"])


def load_account_window(spec, hours, *, root=None, before=None) -> SatelliteWindow:
    """Read an account source's user-placed files for ``hours``; refused by
    name when the directory holds none for the window."""
    directory = account_directory(spec, root)
    window = SatelliteWindow(spec["name"], float(spec["nominal_sub_longitude"]), tuple(hours))
    reader = {"detection_netcdf": read_detection_netcdf, "detection_csv": read_detection_csv}[spec["format"]]
    files = sorted(directory.glob(spec["file_glob"])) if directory.is_dir() else []
    first, end = hours[0], hours[-1] + timedelta(hours=1)
    for path in files:
        try:
            when = _file_time(path, spec)
        except GeoFrpRefused:
            continue
        if not (first <= when < end) or (before is not None and when + timedelta(seconds=spec["latency_s"]) > before):
            continue
        add_scan(window, reader(path, spec))
    if not window.scans:
        raise GeoFrpRefused(
            f"{spec['name']} ({spec['product']}) needs {spec['account']}, which woof does not have; "
            f"no file of it for {first:%Y-%m-%d %H}-{end:%H} UTC is under {directory}.  Download the "
            "files there yourself to use it; until then the fires only it covers keep the solar curve.")
    return window


def _list_keys(url, opener=None):
    import urllib.request

    keys, marker = [], ""
    while True:
        query = url + (f"&marker={marker}" if marker else "")
        with (opener or urllib.request.urlopen)(query, timeout=60) as response:
            text = response.read().decode()
        page = re.findall(r"<Key>([^<]+)</Key>", text)
        keys += page
        if "<IsTruncated>true</IsTruncated>" not in text or not page:
            return keys
        marker = page[-1]


def load_goes_window(spec, hours, *, cache, before=None, fetch_hour=None,
                     observability=False) -> SatelliteWindow:
    """Fire pixels of a GOES slot over ``hours``, from NOAA's public bucket.

    Each hour is reduced once to its fire pixels and kept as a small
    ``<cache>/<source>/<YYYYMMDDHH>.npz`` (the 1 MB full-disk files are not
    kept); an hour not yet ``latency_s`` old at ``before`` is not read, so a
    hindcast sees only scans a real-time run would have had.

    ``observability`` also reads each scan's quality mask into the window's
    ``coverage`` (kept as ``<YYYYMMDDHH>.coverage.npz``)."""
    fetch_hour = fetch_hour or _fetch_goes_hour
    window = SatelliteWindow(spec["name"], float(spec["nominal_sub_longitude"]), tuple(hours))
    subs = []
    for hour in hours:
        if before is not None and hour + timedelta(hours=1, seconds=spec["latency_s"]) > before:
            continue
        if observability:
            scans, packed = fetch_hour(spec, hour, Path(cache), observability=True)
            window.coverage[window.hours.index(hour)] = packed
        else:
            scans = fetch_hour(spec, hour, Path(cache))
        for scan in scans:
            add_scan(window, scan)
            if scan.sub_longitude is not None:
                subs.append(scan.sub_longitude)
    if subs:
        window.sub_longitude = float(np.median(subs))
    return window


def _fetch_goes_hour(spec, hour, cache, *, observability=False):
    from woof.fetch_routes import _download_object

    platform = _platform(spec, hour)
    store = cache / spec["name"]
    store.mkdir(parents=True, exist_ok=True)
    path = store / f"{hour:%Y%m%d%H}.npz"
    seen_path = store / f"{hour:%Y%m%d%H}.coverage.npz"
    if path.is_file() and (not observability or seen_path.is_file()):
        with np.load(path) as held:
            scans = _scans_from_npz(held)
        if not observability:
            return scans
        with np.load(seen_path) as held:
            return scans, (held["cells"], held["seen"], held["unseen"])
    dense = [] if observability else None
    base = spec["bucket_url"].format(bucket=platform["bucket"])
    keys = _list_keys(f"{base}?prefix={hour.strftime(spec['prefix_format'])}")
    scans = []
    with tempfile.TemporaryDirectory(dir=store) as scratch:
        for key in keys:
            if not key.endswith(".nc"):
                continue
            local = Path(scratch) / Path(key).name
            _download_object(base + key, local, magic="")
            try:
                scans.append(read_goes_fdc(local, spec, coverage=dense))
            finally:
                local.unlink(missing_ok=True)
    complete = hour + timedelta(hours=2) < datetime.now(timezone.utc)
    if complete:
        _write_npz(path, scans, platform)
    if not observability:
        return scans
    packed = pack_coverage(*dense) if dense else (np.zeros(0, np.int64),) * 3
    if complete:
        staged = seen_path.with_name(seen_path.stem + ".part.npz")
        np.savez_compressed(staged, cells=packed[0], seen=packed[1], unseen=packed[2])
        staged.replace(seen_path)
    return scans, packed


def _write_npz(path, scans, platform):
    sizes = np.asarray([s.frp.size for s in scans], dtype=np.int64)
    cat = (lambda attr: np.concatenate([getattr(s, attr) for s in scans]) if scans else np.zeros(0))
    staged = path.with_name(path.stem + ".part.npz")
    np.savez(staged, times=np.asarray([s.time.timestamp() for s in scans], dtype=np.float64),
             subs=np.asarray([s.sub_longitude for s in scans], dtype=np.float64), sizes=sizes,
             latitude=cat("latitude"), longitude=cat("longitude"), frp=cat("frp"),
             satellite=np.asarray(platform["satellite"]))
    staged.replace(path)


def _scans_from_npz(held):
    out, start = [], 0
    for t, sub, n in zip(held["times"], held["subs"], held["sizes"]):
        sl = slice(start, start + int(n))
        start += int(n)
        out.append(Scan(datetime.fromtimestamp(float(t), timezone.utc), held["latitude"][sl].copy(),
                        held["longitude"][sl].copy(), held["frp"][sl].copy(), float(sub)))
    return out


def load_windows(hours, *, cache, before=None, names=None, account_root=None, fetch_goes_hour=None,
                 observability=False):
    """``(windows, refused)``: every source's :class:`SatelliteWindow`, and
    ``{name: reason}`` for those that could not be read (said on stderr)."""
    windows, refused = {}, {}
    for spec in sources_table()["sources"]:
        if names is not None and spec["name"] not in names:
            continue
        try:
            if spec["access"] == "public":
                window = load_goes_window(spec, hours, cache=cache, before=before, fetch_hour=fetch_goes_hour,
                                          observability=observability)
                if not window.scan_counts.any():
                    raise GeoFrpRefused(f"{spec['name']}: no scan posted for {hours[0]:%Y-%m-%d %H}-{hours[-1]:%H} UTC")
            else:
                window = load_account_window(spec, hours, root=account_root, before=before)
            windows[spec["name"]] = window
        except (GeoFrpRefused, OSError) as error:
            refused[spec["name"]] = str(error)
            print(f"warning: geo FRP source refused: {error}", file=sys.stderr, flush=True)
    return windows, refused
