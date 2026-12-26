"""Observed snow cover at the start (opt-in): the IMS snow/no-snow map corrects the forcing's pack.

Why
---
SNODAS (:mod:`woof.ingest.snow_analysis`) gives the start an observed snow
pack over CONUS only.  Outside it the pack is the forcing's own, which can put
snow where the ground is bare or leave bare ground under observed snow.  The
NOAA/NESDIS IMS daily analysis maps snow-covered (4) and snow-free (2) land
over the whole Northern Hemisphere at 1 km (4 km as the fallback), and it is
already read for lake ice (:mod:`woof.ingest.lake_ice`, the same files, the
same acquisition ladder and the same Rust sampler).

The rule
--------
NCEP's own IMS correction (UFS_UTILS ``snow2mdl``, global-workflow
``snow2mdl.nml``: ``snow_cvr_threshold = 50``, ``min_snow_depth = 0.05``):

* a land cell's cover is the fraction of its IMS land pixels mapped
  snow-covered, ``snow / (snow + snow-free)``, over the cell's footprint;
* cover >= 50 %: the cell has snow; a forcing pack thinner than 0.05 m is
  raised to 0.05 m;
* cover < 50 %: the cell is bare; the forcing's pack is removed;
* a cell with no IMS land pixel (water, off the map, the Southern
  Hemisphere) keeps the forcing's pack.

The raised pack's water follows the start's own depth rule (5:1, the rule
:mod:`woof.ingest.snow_analysis` and the MPAS init use: depth = SWE * 5 /
1000), so 0.05 m holds 10 kg m-2.  ``snow2mdl`` writes 10:1 (5 kg m-2); the
5:1 rule is kept so the pack, its depth and the init's snow-cover threshold
(10 kg m-2) agree.  A raised cell takes depth = max(its depth, 0.05 m) and
SWE = max(its SWE, 10 kg m-2): a dense thin pack keeps its water.

Order: the WRF route runs this before SNODAS, so inside SNODAS coverage the
SNODAS pack replaces it (SNODAS assimilates IMS among other inputs) and IMS
decides only outside.

Default off; ``WOOF_SNOW_COVER=ims`` on the WRF route, ``woof hex init
--snow-cover ims`` (``WOOF_HEX_SNOW_COVER``) on hex.  Every run that applies it
records the analysis file, its digest, licence and the counts.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import numpy as np

#: Choices; the first is the default.
CHOICES = ("off", "ims")
ENV = "WOOF_SNOW_COVER"
#: snow2mdl.nml snow_cvr_threshold (%) and min_snow_depth (m).
COVER_THRESHOLD = 0.5
MIN_SNOW_DEPTH_M = 0.05
#: The start's depth rule: depth (m) = SWE (kg m-2) * 5 / 1000.
DEPTH_PER_SWE = 5.0 / 1000.0
_SNOW_FREE, _SNOW = 2, 4


def choice(explicit: str | None = None, *, env: str = ENV, flag: str = ENV) -> tuple[str, str]:
    """``(choice, chosen_by)``: the explicit value, else the environment, else off."""

    if explicit is not None:
        value, by = str(explicit).strip().lower(), flag
    elif os.environ.get(env, "").strip():
        value, by = os.environ[env].strip().lower(), env
    else:
        return CHOICES[0], "default"
    if value not in CHOICES:
        raise ValueError(f"{by}={value!r} must be one of {', '.join(CHOICES)}")
    return value, by


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=None) if value.tzinfo is None else \
        value.astimezone(timezone.utc).replace(tzinfo=None)


def sample_cover(path, pixel_m: float, lat, lon, spacing_m):
    """IMS cover fraction per point and whether it saw land, plus the reader receipt.

    ``spacing_m`` is one footprint for every point or one per point (an
    unstructured mesh); points sharing a window radius are read together.
    """

    from woof.ingest.lake_ice import sample_ims_codes

    lat = np.asarray(lat, dtype=np.float64).ravel()
    lon = np.asarray(lon, dtype=np.float64).ravel()
    spacing = np.broadcast_to(np.asarray(spacing_m, dtype=np.float64), lat.shape)
    # lake_ice.window_radius, per point; above 8 pixels rounded to 8 steps per
    # doubling (at most 1/16 off) so a variable-resolution mesh reads the file
    # a bounded number of times (one read per radius, ~0.5 s at 1 km).
    radius = np.maximum(0, np.floor(spacing / (2.0 * float(pixel_m)))).astype(np.int64)
    step = np.where(radius > 8, 2 ** np.maximum(np.floor(np.log2(np.maximum(radius, 1))) - 3, 0), 1)
    radius = (np.rint(radius / step) * step).astype(np.int64)
    snow = np.zeros(lat.shape, dtype=np.int64)
    bare = np.zeros(lat.shape, dtype=np.int64)
    off_grid = 0
    rows_read = 0
    read = {}
    for value in np.unique(radius):
        pick = radius == value
        counts, _, read = sample_ims_codes(path, lat[pick], lon[pick], radius=int(value))
        snow[pick] = counts[:, _SNOW]
        bare[pick] = counts[:, _SNOW_FREE]
        off_grid += int(read.get("off_grid", 0))
        rows_read += int(read.get("rows_read", 0))
    land = (snow + bare) > 0
    cover = np.where(land, snow / np.maximum(snow + bare, 1), np.nan)
    return cover, land, {**read, "off_grid": off_grid, "rows_read": rows_read, "reads": int(np.unique(radius).size),
                         "window_radius_pixels": sorted({int(v) for v in np.unique(radius)})}


def correct(snow_kg_m2, depth_m, cover, land):
    """The rule above on one field pair: ``(snow, depth, raised, removed)``.

    ``land`` is the cells the rule may touch (land, no sea ice, IMS land seen).
    """

    snow = np.asarray(snow_kg_m2, dtype=np.float64)
    depth = np.asarray(depth_m, dtype=np.float64)
    snowy = land & (cover >= COVER_THRESHOLD)
    bare = land & (cover < COVER_THRESHOLD)
    min_swe = MIN_SNOW_DEPTH_M / DEPTH_PER_SWE
    raised = snowy & ~((depth >= MIN_SNOW_DEPTH_M) & (snow >= min_swe))
    new_depth = np.where(raised, np.maximum(depth, MIN_SNOW_DEPTH_M), depth)
    new_snow = np.where(raised, np.maximum(snow, min_swe), snow)
    removed = bare & ((snow > 0) | (depth > 0))
    new_depth = np.where(bare, 0.0, new_depth)
    new_snow = np.where(bare, 0.0, new_snow)
    return new_snow, new_depth, raised, removed


def observe(valid_time: datetime, lat, lon, spacing_m, *, cache_root=None, opener=None):
    """Acquire the IMS analysis for ``valid_time`` and sample cover; ``None`` when unreadable.

    Returns ``(cover, land, identity)`` or ``(None, None, reason)``.
    """

    from woof.ingest.lake_ice import acquire_observed_lake_ice
    from urllib.request import urlopen

    observation, attempts = acquire_observed_lake_ice(
        _utc(valid_time), cache_root=cache_root, opener=opener or urlopen)
    if observation is None:
        return None, None, "no IMS analysis could be read: " + ("; ".join(attempts) or "none tried")
    try:
        cover, land, read = sample_cover(observation.path, observation.source.pixel_m, lat, lon, spacing_m)
    except (RuntimeError, ValueError, OSError) as error:
        return None, None, f"{observation.path.name}: {error}"
    identity = {**observation.identity(), "citation": observation.source.citation, "reader": read}
    if attempts:
        identity["newer_analyses_unreadable"] = attempts
    return cover, land, identity


def _note(message: str) -> None:
    print(f"note: {message}", file=sys.stderr, flush=True)


def counts_receipt(identity: dict, land_cells: int, seen, raised, removed, snow_before, snow_after,
                   by: str) -> dict:
    seen = np.asarray(seen, bool)
    return {
        "analysis": "ims", "chosen_by": by, **identity,
        "rule": {"cover_threshold": COVER_THRESHOLD, "min_snow_depth_m": MIN_SNOW_DEPTH_M,
                 "depth_rule": "depth = SWE * 5 / 1000 (a raised bare cell)",
                 "from": "UFS_UTILS snow2mdl (global-workflow snow2mdl.nml)"},
        "land_cells": int(land_cells),
        "land_cells_seen": int(seen.sum()),
        "cells_raised_to_min_depth": int(np.count_nonzero(raised)),
        "cells_snow_removed": int(np.count_nonzero(removed)),
        "swe_mean_before_kg_m2": round(float(np.mean(snow_before[seen])), 3) if seen.any() else None,
        "swe_mean_after_kg_m2": round(float(np.mean(snow_after[seen])), 3) if seen.any() else None,
    }


def apply_snow_cover(fields, *, context, landmask=None, lake_mask=None, sea_ice=None,
                     cache_root=None, opener=None):
    """The WRF-route seam (``preprocess_land_surface_soil``): ``(fields, receipt)``.

    Off unless ``WOOF_SNOW_COVER=ims``; ``fields`` is returned as is when off
    or when nothing can be read (the receipt says why).
    """

    chosen, by = choice()
    if chosen == "off":
        return fields, {"analysis": "off", "chosen_by": by}
    if context is None:
        return fields, {"analysis": "none: this route passed no domain context", "chosen_by": by}
    from woof.ingest.snow_analysis import _cell_spacing_m
    from woof.ingest.soil import _host

    lat = np.asarray(context.latitude, dtype=np.float64)
    lon = np.asarray(context.longitude, dtype=np.float64)
    if not (lat > 0).any():
        return fields, {"analysis": "none: IMS maps the Northern Hemisphere only", "chosen_by": by}
    if "SNOW" in fields:
        snow = _host(fields["SNOW"]).astype(np.float64)
        source_field = "SNOW"
    elif "SNOW_EC" in fields:
        snow = 1000.0 * _host(fields["SNOW_EC"]).astype(np.float64)
        source_field = "SNOW_EC"
    else:
        snow, source_field = np.zeros(lat.shape), None
    depth = (_host(fields["SNOWH"]).astype(np.float64) if "SNOWH" in fields
             else snow * DEPTH_PER_SWE)
    land_source = landmask if landmask is not None else fields.get("LANDMASK", fields.get("LANDSEA"))
    land = np.ones(lat.shape, bool) if land_source is None else _host(land_source) >= 0.5
    if lake_mask is not None:
        land &= ~_host(lake_mask).astype(bool)
    ice = sea_ice if sea_ice is not None else fields.get("XICE", fields.get("SEAICE"))
    if ice is not None:
        land &= ~(_host(ice) >= 0.5)
    land &= lat > 0.0  # IMS is a Northern Hemisphere map; its square reaches past the equator
    spacing = _cell_spacing_m(lat, lon)
    cover, seen, identity = observe(context.valid_time, lat, lon, spacing,
                                    cache_root=cache_root, opener=opener)
    if cover is None:
        _note(f"snow cover: {identity}; the forcing's snow stays")
        return fields, {"analysis": f"none: {identity}", "chosen_by": by}
    cover = cover.reshape(lat.shape)
    touch = land & seen.reshape(lat.shape)
    new_snow, new_depth, raised, removed = correct(snow, depth, cover, touch)
    out = dict(fields)
    out["SNOW"] = new_snow
    out["SNOWH"] = new_depth
    receipt = counts_receipt(identity, int(land.sum()), touch, raised, removed, snow, new_snow, by)
    receipt.update(replaced=source_field, footprint_spacing_m=round(float(spacing), 1))
    _note(f"snow cover: IMS {identity['analysis_valid_time']} on {receipt['land_cells_seen']} of "
          f"{receipt['land_cells']} land cell(s): {receipt['cells_raised_to_min_depth']} raised to "
          f"{MIN_SNOW_DEPTH_M} m, {receipt['cells_snow_removed']} cleared")
    return out, receipt


__all__ = ["CHOICES", "COVER_THRESHOLD", "ENV", "MIN_SNOW_DEPTH_M", "apply_snow_cover", "choice",
           "correct", "observe", "sample_cover"]
