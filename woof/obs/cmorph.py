"""NOAA CMORPH Climate Data Record precipitation: fetch, decode, accumulate, regrid.

The CMORPH CDR (Xie et al. 2017; NCEI C00948) is a satellite precipitation
analysis, bias-corrected against the CPC daily gauge analysis over land and
GPCP over ocean, on 60S-60N.  It is published without restriction
("No constraints on data access or use") in the public AWS bucket
``noaa-cdr-precip-cmorph-pds``.  Three of its products are rows of
``tools/rustwx/crates/rw-obs/data/precipitation-hdf-products.json``:

=================================  ==========  ==========  =================
product                            grid        period      native units
=================================  ==========  ==========  =================
``cmorph-cdr-v1-8km-30min``        8 km        30 min      mm/hr (2 a file)
``cmorph-cdr-v1-0.25deg-hourly``   0.25 deg    1 h         mm/hr
``cmorph-cdr-v1-0.25deg-daily``    0.25 deg    00Z-00Z     mm/day
=================================  ==========  ==========  =================

It is the precipitation reference where neither radar nor IMERG serves a
case (southern Africa has no public radar composite, and IMERG Final was
missing for December 2025 - February 2026 when this loader was added).

Everything that touches the files runs in ``rw_precip`` (the same Rust
decoder that reads IMERG and the CPC gauge grids): ``fetch`` retrieves the
objects a window needs into a cache, ``decode-hdf`` turns one period into a
``gpuwm-obs.obs-grid.v1`` pack in mm with its validity mask, and
``accumulate`` sums consecutive periods, refusing gaps and keeping a cell
valid only where every period observed it.  The file's own closed time
bounds (``[t, t + 1799]`` for a half hour) are converted to half-open periods
by the row's ``time_bounds_last_included_tick_seconds``.

Limits worth knowing:

* the bounding box is taken in -180..180 longitude and the files' grid starts
  at 0 E, so a box that straddles the prime meridian is refused; split it;
* the CDR is a reprocessed record with a latency of months (the interim
  record extends it); a window not yet published is a fetch error;
* the CDR documentation notes a cold-season (October-April) low bias where
  the microwave retrievals miss snowfall and light rain;
* ``regrid_to_grid`` is a remap of observation centres onto model centres
  (``woof.verify.obs.regrid``), not an exact area-overlap conservative remap.
  For a model grid finer than CMORPH, score on the CMORPH grid instead
  (average the model onto it with ``cell_average``), or accept that each
  model cell takes its nearest CMORPH value.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from woof.obs.frontdoor import PRECIP
from woof.obs.obspack import read_geo_pack, read_grid_pack

#: The CMORPH CDR rows and the period length (seconds) each one carries.
PRODUCTS: dict[str, int] = {
    "cmorph-cdr-v1-8km-30min": 1800,
    "cmorph-cdr-v1-0.25deg-hourly": 3600,
    "cmorph-cdr-v1-0.25deg-daily": 86400,
}

#: The public bucket the rows name; ``archive=`` overrides it (a mirror).
ARCHIVE = "https://noaa-cdr-precip-cmorph-pds.s3.amazonaws.com"

_FETCH_SCHEMA = "gpuwm-obs.precipitation-fetch.v1"
_DECODE_SCHEMA = "gpuwm-obs.precipitation.v1"


def _instant(value) -> datetime:
    if isinstance(value, datetime):
        when = value
    else:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def _spelled(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def _bbox(bbox) -> str:
    west, south, east, north = (float(x) for x in bbox)
    return f"{west!r},{south!r},{east!r},{north!r}"


@dataclass(frozen=True)
class CmorphWindow:
    """One prepared window: per-period packs, their total, and receipts."""

    product: str
    start: str
    end: str
    geometry: Path
    periods: tuple[Path, ...]
    total: Path
    fetch_record: dict


def prepare_window(product: str, start, end, *, bbox, cache_dir, out_dir,
                   archive: str | None = None,
                   binary: Path | None = None) -> CmorphWindow:
    """Fetch, decode and accumulate CMORPH over ``(start, end]`` in ``bbox``.

    ``bbox`` is ``(west, south, east, north)`` in degrees.  The window must be
    a whole number of the product's periods on its own boundaries (half
    hours, hours, or 00Z days).  Every period is decoded to its own pack in
    ``out_dir`` against one shared geometry pack; ``total`` is their sum over
    the window (the single period itself when the window is one period).
    """

    if product not in PRODUCTS:
        raise ValueError(f"unknown CMORPH product {product!r}; expected one of "
                         f"{sorted(PRODUCTS)}")
    begin, finish = _instant(start), _instant(end)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = PRECIP.require() if binary is None else Path(binary)
    arguments = ["--product", product, "--start", _spelled(begin),
                 "--end", _spelled(finish), "--cache", str(Path(cache_dir))]
    if archive is not None:
        arguments += ["--archive", archive]
    record = PRECIP.run("fetch", arguments, schema=_FETCH_SCHEMA, binary=binary)
    box = _bbox(bbox)
    # One geometry per product and box: decode-hdf refuses a geometry pack that
    # differs from the granule's, so a reused out_dir must not share one.
    tag = hashlib.sha256(box.encode()).hexdigest()[:12]
    geometry = out_dir / f"{product}.{tag}.geometry.obspack"
    periods: list[Path] = []
    for entry in record["files"]:
        for period_end in entry["period_ends"]:
            stamp = _instant(period_end).strftime("%Y%m%dT%H%M%S")
            out = out_dir / f"{product}.{stamp}.obspack"
            PRECIP.run("decode-hdf", [
                "--file", entry["path"], "--product", product,
                "--bbox", box, "--valid-time", _spelled(_instant(period_end)),
                "--geometry", str(geometry), "--out", str(out)],
                schema=_DECODE_SCHEMA, binary=binary)
            periods.append(out)
    if len(periods) == 1:
        total = periods[0]
    else:
        total = out_dir / (f"{product}.total.{begin.strftime('%Y%m%dT%H%M%S')}-"
                           f"{finish.strftime('%Y%m%dT%H%M%S')}.obspack")
        arguments = []
        for path in periods:
            arguments += ["--input", str(path)]
        PRECIP.run("accumulate", [*arguments, "--start", _spelled(begin),
                                  "--end", _spelled(finish), "--out", str(total)],
                   schema=_DECODE_SCHEMA, binary=binary)
    return CmorphWindow(product=product, start=_spelled(begin), end=_spelled(finish),
                        geometry=geometry, periods=tuple(periods), total=total,
                        fetch_record=record)


def precipitation_source(window: CmorphWindow, *, totals: bool = False,
                         minimum_observed_fraction=None):
    """The window as a :class:`woof.obs.precipitation.PrecipitationSource`.

    By default the per-period packs (fixed duration, so a forecast scored at
    each period end); with ``totals=True`` the window total alone.
    """

    from woof.obs.precipitation import PrecipitationSource  # noqa: PLC0415

    if totals:
        meta = read_grid_pack(window.total).meta
        return PrecipitationSource(
            [window.total], window.geometry,
            accumulation_seconds=int(meta["accumulation_seconds"]),
            minimum_observed_fraction=minimum_observed_fraction)
    return PrecipitationSource(
        window.periods, window.geometry,
        accumulation_seconds=PRODUCTS[window.product],
        minimum_observed_fraction=minimum_observed_fraction)


def source_spacing_m(geometry_pack) -> float:
    """The largest centre-to-centre spacing of a geometry pack, in metres."""

    from woof.verify.obs.regrid import EARTH_RADIUS_M  # noqa: PLC0415

    latitude, longitude = read_geo_pack(geometry_pack)
    if latitude.shape[0] < 2 or latitude.shape[1] < 2:
        raise ValueError("a spacing needs at least two rows and two columns")
    dlat = float(np.max(np.abs(np.diff(latitude, axis=0))))
    dlon = float(np.max(np.abs(np.diff(longitude, axis=1))))
    if dlon > 180.0:
        dlon = 360.0 - dlon
    return math.radians(max(dlat, dlon)) * EARTH_RADIUS_M


def regrid_to_grid(field_pack, geometry_pack, *, destination_latitude,
                   destination_longitude, method: str = "nearest",
                   max_distance_m: float | None = None):
    """A CMORPH pack on a model grid: ``(values_mm, valid, plan)``.

    ``method`` is a registered remap of :mod:`woof.verify.obs.regrid`.  The
    default distance bound is the diagonal half-spacing of the CMORPH grid, so
    a model cell outside the decoded box (or past 60 degrees) is invalid, not
    filled from the nearest edge.  Validity is remapped with the values: a
    missing CMORPH cell never becomes a dry model cell.
    """

    from woof.verify.obs.regrid import regrid_field  # noqa: PLC0415

    pack = read_grid_pack(field_pack)
    if pack.meta.get("quantity") != "precipitation_accumulation" or pack.meta.get("units") != "mm":
        raise ValueError(f"{field_pack} is not a precipitation accumulation in mm")
    latitude, longitude = read_geo_pack(geometry_pack)
    if max_distance_m is None:
        max_distance_m = source_spacing_m(geometry_pack) * math.sqrt(0.5)
    values, valid, plan = regrid_field(
        source_latitude=latitude, source_longitude=longitude,
        destination_latitude=np.asarray(destination_latitude, dtype=np.float64),
        destination_longitude=np.asarray(destination_longitude, dtype=np.float64),
        values=np.asarray(pack.array("values"), dtype=np.float64),
        valid=np.asarray(pack.array("valid"), dtype=bool),
        method=method, max_distance_m=float(max_distance_m))
    return values, valid, plan


__all__ = ["ARCHIVE", "PRODUCTS", "CmorphWindow", "precipitation_source",
           "prepare_window", "regrid_to_grid", "source_spacing_m"]
