"""Canonical frozen SHA-256 locked configurations for WOOF-RDA."""
from __future__ import annotations

from pathlib import Path

CONFIGS_DIR = Path(__file__).resolve().parent
CONFIG_LOCK_FILE = CONFIGS_DIR / "CONFIG_SHA256SUMS.json"

DEFAULT_CONFIGS = {
    ("4dvar", "rrfs"): CONFIGS_DIR / "4dvar_rrfs_2026-12-07.yaml",
    ("4dvar", "hrrr"): CONFIGS_DIR / "4dvar_hrrr_2026-12-07.yaml",
    ("fast", "hrrr"): CONFIGS_DIR / "fast_2026-12-07.yaml",
    ("fast", "rrfs"): CONFIGS_DIR / "fast_2026-12-07.yaml",
}

# Fork recipes (reconciliation plan items R1 and R3): a region outside the United States and the fork's
# backgrounds, locked in their own table (upstream's CONFIG_SHA256SUMS.json stays upstream's file).  No default:
# `woof rda run --config NAME` picks one.  Key: (engine, region).  The ``area`` recipe's region is the command
# line's --area (woof_rda.area); `woof rda run --engine 4dvar --area ...` on a fork background takes it by default,
# or the ``area_spherical`` recipe (observations.locator: spherical) for an area across the 180th meridian, over
# every longitude or near a pole (woof_rda.locator).
FORK_CONFIG_LOCK_FILE = CONFIGS_DIR / "FORK_CONFIG_SHA256SUMS.json"
# "RDA anywhere" A4: the ``area_ro`` and ``area_spherical_ro`` recipes (2026-12-14) are the 2026-12-13 ones with
# radio occultation and GDAS PrepBUFR as a second source, taken with ``woof rda run --area ... --radio-occultation``;
# the 2026-12-13 recipes stay the any-area defaults.
# "RDA anywhere" A10: the ``area_radar`` and ``area_spherical_radar`` recipes (2026-12-15) are the 2026-12-13 ones
# with the 2-D composite-reflectivity term, taken with ``woof rda run --area ... --composite-radar``.
# The ``area_ro_radar`` and ``area_spherical_ro_radar`` recipes (2026-12-15) carry both, taken with ``--radio-occultation
# --composite-radar``.
FORK_RECIPES = {
    ("4dvar", "area"): "4dvar_area_ifs_2026-12-13.yaml",
    ("4dvar", "area_spherical"): "4dvar_area_spherical_ifs_2026-12-13.yaml",
    ("4dvar", "area_ro"): "4dvar_area_ifs_2026-12-14.yaml",
    ("4dvar", "area_spherical_ro"): "4dvar_area_spherical_ifs_2026-12-14.yaml",
    ("4dvar", "area_radar"): "4dvar_area_radar_ifs_2026-12-15.yaml",
    ("4dvar", "area_spherical_radar"): "4dvar_area_spherical_radar_ifs_2026-12-15.yaml",
    ("4dvar", "area_ro_radar"): "4dvar_area_ro_radar_ifs_2026-12-15.yaml",
    ("4dvar", "area_spherical_ro_radar"): "4dvar_area_spherical_ro_radar_ifs_2026-12-15.yaml",
    ("4dvar", "europe"): "4dvar_europe_ifs_2026-12-13.yaml",
    ("4dvar", "southern_africa"): "4dvar_southern_africa_ifs_2026-12-13.yaml",
    # "RDA anywhere" A9: the fast engine on any WSR-88D (the lower 48 and the sites outside it) from the fork's global
    # backgrounds; `woof rda run --engine fast --background gfs|ifs|ifs-0p1` takes it.  HRRR stays the fast default.
    ("fast", "nexrad"): "fast_nexrad_2026-12-15.yaml",
}

# One name for a recipe with a file for each part of the day: name -> engine, background, and (first hour, last hour, file)
# by the UTC hour the window ends in. A range may run over midnight; together they hold every hour once.
RECIPES_BY_HOUR = {
    "measured-spread": ("4dvar", "hrrr", ((6, 13, "4dvar_hrrr_2025-table_morning.yaml"),
                                          (14, 5, "4dvar_hrrr_2025-table_daytime.yaml"))),
}
