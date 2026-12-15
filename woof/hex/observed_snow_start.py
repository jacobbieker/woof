"""Observed snow on a hex start (opt-in): the SNODAS analysis replaces the forcing's snowpack.

The WRF route already starts from observed snow wherever an analysis covers the domain
(:mod:`woof.ingest.snow_analysis`, called from the land-surface seam every WRF-route initializer
shares; ``WOOF_SNOW_ANALYSIS=off`` is its opt-out).  The hex init door had no such step: a hex start
took the forcing's snow as decoded, and the forcings start the spring pack at 1-43 % of SNOTEL's snow
water (that module's docstring has the measurements).

This module is the same analysis on the mesh, and it is OFF by default on hex: ``woof hex init
--snow-analysis snodas`` (or ``WOOF_HEX_SNOW_ANALYSIS=snodas`` in the environment, which every road
that runs the init door inherits) turns it on.  It reads the same rows
(``woof/data/snow/snow-analysis.v1.json``), the same files and the same reader as the WRF route, and
takes the same quantities:

* every land cell the analysis covers (``landmask == 1``, not sea ice) takes the analysis's
  grid-cell mean snow water (kg m-2) and depth (m), averaged over the analysis pixels inside the
  cell's own footprint (its centre spacing from ``areaCell``, so a variable-resolution mesh
  averages over each cell's own width);
* a footprint whose depth is too small for its water (a density above water) takes real.exe's
  200 kg m-3 rule, as on the WRF route;
* then the init's own rules are applied again on the cells it changed, so the start is what
  ``rw_mpas_init`` would have written for that snow: the 2000 kg m-2 ceiling with the density kept
  (``init/caps.rs`` ``cap_snow``) and the snow-cover flag ``snowc = 1`` where ``snow >= 10 kg m-2``
  (``init/soil.rs`` ``init_surface_companions``).

Cells the analysis does not cover, water, sea ice and every cell outside the coverage keep the init
exactly.  An analysis that cannot be fetched or read leaves the init unchanged and says why in the
receipt and on stderr; it never stops an init.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
import sys

import numpy as np

#: ``--snow-analysis`` values; the first is the default.
CHOICES = ("off", "snodas")
ENV = "WOOF_HEX_SNOW_ANALYSIS"

#: rw_mpas_init's snow ceiling and cover threshold (init/caps.rs, init/soil.rs).
SNOW_WATER_CAP_KG_M2 = 2000.0
SNOW_COVER_THRESHOLD_KG_M2 = 10.0

EARTH_RADIUS_M = 6371229.0


def resolve_choice(explicit: str | None) -> tuple[str, str]:
    """``(choice, chosen_by)``: the flag, else ``$WOOF_HEX_SNOW_ANALYSIS``, else off."""

    if explicit is not None:
        value, by = str(explicit).strip().lower(), "--snow-analysis"
    elif os.environ.get(ENV, "").strip():
        value, by = os.environ[ENV].strip().lower(), ENV
    else:
        return CHOICES[0], "default"
    if value not in CHOICES:
        raise ValueError(f"{by}={value!r} must be one of {', '.join(CHOICES)}")
    return value, by


def parse_start_time(text: str) -> datetime:
    """``YYYY-MM-DD_HH:MM:SS`` (MPAS) as an aware UTC time."""

    return datetime.strptime(str(text).strip(), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)


def cell_spacing_m(area_cell, sphere_radius: float) -> np.ndarray:
    """The centre-to-centre spacing of hexagons of the given areas, metres.

    MPAS meshes store ``areaCell`` on the unit sphere (``sphere_radius`` 1) or on the Earth; a
    regular hexagon of area A has centres ``sqrt(2 A / sqrt(3))`` apart.
    """

    area = np.asarray(area_cell, dtype=np.float64)
    if float(sphere_radius) < 2.0:
        area = area * EARTH_RADIUS_M ** 2
    return np.sqrt(area * 2.0 / math.sqrt(3.0))


def _note(message: str, *, warning: bool = False) -> None:
    print(("warning: " if warning else "note: ") + "hex snow: " + message, file=sys.stderr, flush=True)


def overlay_snow(*, lat_deg, lon_deg, spacing_m, land, snow, snowh, snowc, valid_time: datetime,
                 rules=None):
    """Observed snow on the covered land cells of a mesh.

    All arrays are per cell.  ``land`` is the land, not-sea-ice mask.  Returns ``(snow, snowh,
    snowc, receipt)``; the three arrays are the inputs themselves when nothing changed.
    """

    from woof.ingest import snow_analysis as sa

    rules = rules if rules is not None else sa.load_rules()
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = ((np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0
    land = np.asarray(land, dtype=bool)
    spacing = np.broadcast_to(np.asarray(spacing_m, dtype=np.float64), lat.shape)
    start = sa._utc(valid_time)
    reasons = []
    for row in rules["analyses"]:
        dates = sa.analysis_times(row, start)
        if not dates:
            reasons.append(f"{row['id']}: no analysis within {row['max_age_hours']} h before "
                           f"{start:%Y-%m-%d %H}Z (archive from {row['valid_from']})")
            continue
        box = row["coverage_box"]
        candidate = land & (lat >= box["lat"][0]) & (lat <= box["lat"][1]) \
            & (lon >= box["lon"][0]) & (lon <= box["lon"][1])
        if not candidate.any():
            reasons.append(f"{row['id']}: no land cell of the mesh lies inside its coverage")
            continue
        where = np.flatnonzero(candidate)
        read, path, swe_m, depth_m, found, tried = sa.read_analysis_on_points(
            row, dates, lat[where], lon[where], spacing[where])
        if read is None:
            reasons.append(f"{row['id']}: " + "; ".join(tried))
            _note(f"analysis {row['id']} unavailable ({'; '.join(tried)}); the init's snow stays",
                  warning=True)
            continue
        if not found.any():
            reasons.append(f"{row['id']}: covers none of the mesh's land")
            continue
        new_swe, new_depth, thin = sa.analysis_pack(swe_m, depth_m)
        over = new_swe > SNOW_WATER_CAP_KG_M2
        new_depth = np.where(over, new_depth * SNOW_WATER_CAP_KG_M2 / np.where(over, new_swe, 1.0),
                             new_depth)
        new_swe = np.minimum(new_swe, SNOW_WATER_CAP_KG_M2)
        cells = where[found]
        out_snow = np.array(snow, copy=True)
        out_snowh = np.array(snowh, copy=True)
        out_snowc = np.array(snowc, copy=True)
        before = float(np.asarray(snow, dtype=np.float64)[cells].mean())
        out_snow[cells] = new_swe[found]
        out_snowh[cells] = new_depth[found]
        out_snowc[cells] = (new_swe[found] >= SNOW_COVER_THRESHOLD_KG_M2).astype(out_snowc.dtype)
        dense = new_depth[found] > 0.05
        receipt = {
            "choice": "snodas",
            "analysis": row["id"],
            "analysis_time": f"{read:%Y-%m-%dT%H}Z",
            "newer_analyses_unreadable": tried,
            "file": str(path),
            "licence": row.get("licence"),
            "rules": "woof/data/snow/snow-analysis.v1.json",
            "land_cells": int(land.sum()),
            "land_cells_covered": int(cells.size),
            "land_cells_in_box_not_covered": int(where.size - cells.size),
            "footprint_spacing_m": {"min": round(float(spacing[cells].min()), 1),
                                    "max": round(float(spacing[cells].max()), 1)},
            "swe_mean_before_kg_m2": round(before, 2),
            "swe_mean_after_kg_m2": round(float(out_snow[cells].mean()), 2),
            "density_median_kg_m3": (round(float(np.median(new_swe[found][dense] / new_depth[found][dense])), 1)
                                     if dense.any() else None),
            "depth_rule_cells": int(np.count_nonzero(thin[found])),
            "cells_capped": int(np.count_nonzero(over[found])),
        }
        _note(f"{row['id']} {read:%Y-%m-%d %H}Z on {cells.size} of {int(land.sum())} land cell(s); mean SWE "
              f"{before:.1f} -> {receipt['swe_mean_after_kg_m2']:.1f} kg/m2 there")
        return out_snow, out_snowh, out_snowc, receipt
    return snow, snowh, snowc, {"choice": "snodas", "analysis": "none: " + "; ".join(reasons)}


#: ``--snow-cover`` values (woof/ingest/snow_cover.py); the first is the default.
COVER_CHOICES = ("off", "ims")
COVER_ENV = "WOOF_HEX_SNOW_COVER"


def resolve_cover_choice(explicit: str | None) -> tuple[str, str]:
    from woof.ingest.snow_cover import choice

    return choice(explicit, env=COVER_ENV, flag="--snow-cover")


def overlay_cover(*, lat_deg, lon_deg, spacing_m, land, snow, snowh, snowc, valid_time: datetime,
                  chosen_by: str = "--snow-cover", cache_root=None, opener=None):
    """The IMS snow-cover correction (woof/ingest/snow_cover.py) on a mesh's land cells.

    Runs before :func:`overlay_snow`, so where SNODAS covers, its pack replaces this one.
    Returns ``(snow, snowh, snowc, receipt)``; the inputs themselves when nothing changed.
    """

    from woof.ingest import snow_cover as sc

    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = ((np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0
    land = np.asarray(land, dtype=bool)
    spacing = np.broadcast_to(np.asarray(spacing_m, dtype=np.float64), lat.shape)
    candidate = land & (lat > 0.0)
    if not candidate.any():
        return snow, snowh, snowc, {"choice": "ims", "chosen_by": chosen_by,
                                    "analysis": "none: no land cell in the Northern Hemisphere (IMS)"}
    where = np.flatnonzero(candidate)
    cover, seen, identity = sc.observe(valid_time, lat[where], lon[where], spacing[where],
                                       cache_root=cache_root, opener=opener)
    if cover is None:
        _note(f"snow cover: {identity}; the init's snow stays", warning=True)
        return snow, snowh, snowc, {"choice": "ims", "chosen_by": chosen_by, "analysis": f"none: {identity}"}
    before_snow = np.asarray(snow, dtype=np.float64)[where]
    new_snow, new_depth, raised, removed = sc.correct(
        before_snow, np.asarray(snowh, dtype=np.float64)[where], cover, seen)
    # Only cells the rule changed take the init's cap again (a raised pack keeps a forcing pack's
    # water); every other cell is left exactly as the init wrote it.
    over = (raised | removed) & (new_snow > SNOW_WATER_CAP_KG_M2)
    new_depth = np.where(over, new_depth * SNOW_WATER_CAP_KG_M2 / np.where(over, new_snow, 1.0), new_depth)
    new_snow = np.minimum(new_snow, SNOW_WATER_CAP_KG_M2)
    out_snow, out_snowh, out_snowc = (np.array(a, copy=True) for a in (snow, snowh, snowc))
    out_snow[where] = new_snow
    out_snowh[where] = new_depth
    changed = where[raised | removed]
    out_snowc[changed] = (out_snow[changed] >= SNOW_COVER_THRESHOLD_KG_M2).astype(out_snowc.dtype)
    receipt = {"choice": "ims", **sc.counts_receipt(identity, int(land.sum()), seen, raised, removed,
                                                     before_snow, new_snow, chosen_by)}
    receipt["footprint_spacing_m"] = {"min": round(float(spacing[where].min()), 1),
                                      "max": round(float(spacing[where].max()), 1)}
    _note(f"IMS snow cover {identity['analysis_valid_time']} on {receipt['land_cells_seen']} of "
          f"{int(land.sum())} land cell(s): {receipt['cells_raised_to_min_depth']} raised, "
          f"{receipt['cells_snow_removed']} cleared")
    return out_snow, out_snowh, out_snowc, receipt


__all__ = ["CHOICES", "COVER_CHOICES", "COVER_ENV", "ENV", "cell_spacing_m", "overlay_cover",
           "overlay_snow", "parse_start_time", "resolve_choice", "resolve_cover_choice"]
