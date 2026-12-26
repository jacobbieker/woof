"""Region profiles of WOOF-RDA (fork; reconciliation plan item R1, user decision D3).

Upstream WOOF-RDA 1.2.4 runs over the contiguous United States only: the 4dvar engine's command line hard-codes
lat 24..50 and lon -126..-66, and the fast engine reads the same limits from its recipe's
``start_analysis.domain_guard``.  Nothing in the numerical core is US-specific (the mesh is a hex MPAS mesh,
Coriolis comes from each cell's latitude, the B constants are not geographic), so the region is a profile here.

A recipe names its region with a top-level ``region`` key: the name of a built-in profile (:data:`BUILTIN`), a
mapping with the same fields (any region), or ``area``: the command line's ``--area`` (:mod:`woof_rda.area`; a box,
a circle, a polar cap or the globe), so one locked recipe runs any area (:func:`from_area`).
A recipe without the key is ``conus``, so upstream's recipes, and every
CONUS run, keep upstream's guard, refusal text and word guard unchanged.

A profile carries:

* its box (``lat_bounds_deg``, ``lon_bounds_deg``, longitudes -180..180 with low < high, so a box cannot cross
  the dateline): the run's centre and the four corners of ``--bounds`` must lie inside it (when they are given);
* its radar network: ``nexrad`` (the 144 lower-48 WSR-88D sites of ``woof_rda.obs.nexrad_sites``; for the
  built-in ``nexrad`` region also the WSR-88Ds outside the lower 48) or none.  Outside the WSR-88D footprint RDA
  runs without radar (user decision 2026-12-10), so no other network exists yet;
* the engines that may run there: the fast engine assimilates radar first and stays on NEXRAD regions: ``conus``
  (upstream's recipes) and ``nexrad`` (fork, "RDA anywhere" item A9: wherever a WSR-88D sees the domain, the lower
  48, Alaska, Hawaii, Puerto Rico, Guam, Korea and Okinawa, on the fork's global backgrounds);
* the extra words its public products must not carry (:func:`forbidden_public_patterns`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .area import Area
from .errors import MissingDataError, RefusedInputError

RADAR_NETWORKS = ("nexrad",)
ENGINES = ("4dvar", "fast")


@dataclass(frozen=True)
class RegionProfile:
    """One region: its box, radar network and engines (module docstring)."""

    name: str
    lat_bounds_deg: Tuple[float, float]
    lon_bounds_deg: Tuple[float, float]
    radar_network: Optional[str]
    min_covering_radars: int
    radar_max_range_km: float
    refusal_reason: str
    engines: Tuple[str, ...]
    #: words (regular expressions, case-insensitive) the public products must not carry, beyond upstream's
    public_forbidden: Tuple[str, ...] = field(default=())
    #: the command line's area (woof_rda.area) of a recipe with ``region: area``; None for every other profile
    area: Optional["Area"] = field(default=None)

    def domain_guard(self) -> Dict[str, Any]:
        """The recipe-shaped ``domain_guard`` mapping (``start_analysis.domain_guard`` of the fast recipe)."""
        return {
            "conus_only": self.name == "conus",
            "lat_bounds_deg": [float(self.lat_bounds_deg[0]), float(self.lat_bounds_deg[1])],
            "lon_bounds_deg": [float(self.lon_bounds_deg[0]), float(self.lon_bounds_deg[1])],
            "min_covering_radars": int(self.min_covering_radars),
            "radar_max_range_km": float(self.radar_max_range_km),
            "refusal_reason": self.refusal_reason,
        }

    def as_receipt(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "lat_bounds_deg": list(self.lat_bounds_deg),
            "lon_bounds_deg": list(self.lon_bounds_deg),
            "radar_network": self.radar_network,
            "min_covering_radars": self.min_covering_radars,
            "engines": list(self.engines),
            **({"area": self.area.as_receipt()} if self.area is not None else {}),
        }


#: Upstream's own words and limits (woof_rda/cli.py of upstream 1.2.4), so a CONUS run refuses as it did.
CONUS = RegionProfile(
    name="conus",
    lat_bounds_deg=(24.0, 50.0),
    lon_bounds_deg=(-126.0, -66.0),
    radar_network="nexrad",
    min_covering_radars=1,
    radar_max_range_km=230.0,
    refusal_reason="Weather radar coverage and regional analysis cover the contiguous United States only.",
    engines=("4dvar", "fast"),
)

#: Words outside the United States: the global and European sources the non-CONUS inputs come from.
_NON_US_SOURCES = (r"\bIFS\b", r"\bECMWF\b", r"\bGFS\b", r"\bNCEP\b", r"\bWIS2\b", r"\bEUMETSAT\b", r"\bMTG\b",
                   r"\bFCI\b")

BUILTIN: Dict[str, RegionProfile] = {
    "conus": CONUS,
    "europe": RegionProfile(
        name="europe",
        lat_bounds_deg=(30.0, 72.0),
        lon_bounds_deg=(-30.0, 45.0),
        radar_network=None,
        min_covering_radars=0,
        radar_max_range_km=0.0,
        refusal_reason="This recipe's regional analysis covers Europe only.",
        engines=("4dvar",),
        public_forbidden=_NON_US_SOURCES,
    ),
    "southern_africa": RegionProfile(
        name="southern_africa",
        lat_bounds_deg=(-36.0, -15.0),
        lon_bounds_deg=(10.0, 42.0),
        radar_network=None,
        min_covering_radars=0,
        radar_max_range_km=0.0,
        refusal_reason="This recipe's regional analysis covers southern Africa only.",
        engines=("4dvar",),
        public_forbidden=_NON_US_SOURCES,
    ),
    # fork (A9): the fast engine wherever a WSR-88D sees the domain; its box is the globe, so the radar check
    # (every WSR-88D, woof_rda.obs.nexrad_sites.ALL_SITES) is the guard.  An area across the 180th meridian is
    # refused by assert_area_in_region (no WSR-88D lies within range of it).
    "nexrad": RegionProfile(
        name="nexrad",
        lat_bounds_deg=(-90.0, 90.0),
        lon_bounds_deg=(-180.0, 180.0),
        radar_network="nexrad",
        min_covering_radars=1,
        radar_max_range_km=230.0,
        refusal_reason=("This recipe's analysis runs where a WSR-88D sees the domain: the lower 48, Alaska, Hawaii, "
                        "Puerto Rico, Guam, Korea and Okinawa."),
        engines=("fast",),
        public_forbidden=_NON_US_SOURCES,
    ),
}

_FIELDS = ("lat_bounds_deg", "lon_bounds_deg", "radar_network", "min_covering_radars", "radar_max_range_km",
           "refusal_reason", "engines")


def _pair(value: Any, key: str, lo: float, hi: float) -> Tuple[float, float]:
    try:
        a, b = (float(v) for v in value)
    except Exception as exc:
        raise RefusedInputError(f"INVALID REGION {key}: expected [low, high], got {value!r}") from exc
    if not (lo <= a < b <= hi):
        raise RefusedInputError(f"INVALID REGION {key}: [{a}, {b}] must be increasing within [{lo}, {hi}]")
    return a, b


def from_mapping(doc: Mapping[str, Any]) -> RegionProfile:
    """A profile from a recipe's ``region`` mapping (every field of :class:`RegionProfile` but the word list)."""
    missing = [k for k in ("name", *_FIELDS) if k not in doc]
    if missing:
        raise RefusedInputError(f"INVALID REGION: missing {missing}")
    unknown = sorted(set(doc) - {"name", *_FIELDS, "public_forbidden"})
    if unknown:
        raise RefusedInputError(f"INVALID REGION: unknown keys {unknown}")
    name = str(doc["name"])
    if name in BUILTIN or name == AREA_REGION:
        raise RefusedInputError(f"INVALID REGION: {name!r} is a built-in region; name it as region: {name}")
    network = doc["radar_network"]
    if network is not None and network not in RADAR_NETWORKS:
        raise RefusedInputError(f"INVALID REGION radar_network {network!r}: expected one of {list(RADAR_NETWORKS)} or null")
    if not isinstance(doc["engines"], (list, tuple)):
        raise RefusedInputError(f"INVALID REGION engines {doc['engines']!r}: expected a list")
    engines = tuple(str(e) for e in doc["engines"])
    if not engines or any(e not in ENGINES for e in engines):
        raise RefusedInputError(f"INVALID REGION engines {list(engines)}: expected a subset of {list(ENGINES)}")
    if "fast" in engines and network is None:
        raise RefusedInputError("INVALID REGION: the fast engine assimilates radar first; a region without a radar "
                                "network runs the 4dvar engine only")
    if "fast" in engines:
        # the fast engine guards its domain with its own recipe's start_analysis.domain_guard (CONUS) or the
        # built-in nexrad region's radar check
        raise RefusedInputError("INVALID REGION: the fast engine runs on the built-in conus and nexrad regions only")
    try:
        min_radars = int(doc["min_covering_radars"])
        max_range = float(doc["radar_max_range_km"])
    except (TypeError, ValueError) as exc:
        raise RefusedInputError(f"INVALID REGION radar numbers: {exc}") from exc
    if min_radars < 0 or not (max_range >= 0.0):
        raise RefusedInputError("INVALID REGION: min_covering_radars and radar_max_range_km must be >= 0")
    if network is None and min_radars != 0:
        raise RefusedInputError("INVALID REGION: min_covering_radars must be 0 without a radar network")
    raw_words = doc.get("public_forbidden", ()) or ()
    if not isinstance(raw_words, (list, tuple)):
        raise RefusedInputError(f"INVALID REGION public_forbidden {raw_words!r}: expected a list of patterns")
    words = tuple(str(w) for w in raw_words)
    for w in words:
        try:
            re.compile(w)
        except re.error as exc:
            raise RefusedInputError(f"INVALID REGION public_forbidden pattern {w!r}: {exc}") from exc
    if not name.strip():
        raise RefusedInputError("INVALID REGION: name must be a non-empty string")
    return RegionProfile(
        name=name,
        lat_bounds_deg=_pair(doc["lat_bounds_deg"], "lat_bounds_deg", -90.0, 90.0),
        lon_bounds_deg=_pair(doc["lon_bounds_deg"], "lon_bounds_deg", -180.0, 180.0),
        radar_network=network,
        min_covering_radars=min_radars,
        radar_max_range_km=max_range,
        refusal_reason=str(doc["refusal_reason"]),
        engines=engines,
        public_forbidden=_NON_US_SOURCES + words,
    )


#: The fork's any-WSR-88D region (A9): the fast engine on every Level II site, from the fork's backgrounds.
NEXRAD_REGION = "nexrad"
#: The ``region`` value of a recipe whose region is the command line's ``--area`` (woof_rda.area).
AREA_REGION = "area"
#: The configs.FORK_RECIPES key of the any-area recipe with the spherical observation locator (woof_rda.locator).
AREA_SPHERICAL_RECIPE = "area_spherical"


def from_area(area: Area, locator: str = "planar") -> RegionProfile:
    """The profile of a recipe with ``region: area``: the area itself, no radar, the 4dvar engine only.

    Refused by name for an area the regional engine cannot run with the recipe's observation locator
    (:meth:`Area.regional_refusal`, :mod:`woof_rda.locator`)."""
    why = area.regional_refusal(locator)
    if why:
        raise RefusedInputError(f"AREA NOT SUPPORTED ({area.spec}): {why}")
    return RegionProfile(
        name=AREA_REGION,
        lat_bounds_deg=(area.south, area.north),
        lon_bounds_deg=(area.west, area.east),
        radar_network=None,
        min_covering_radars=0,
        radar_max_range_km=0.0,
        refusal_reason=f"This run's analysis covers its --area ({area.spec}) only.",
        engines=("4dvar",),
        public_forbidden=_NON_US_SOURCES,
        area=area,
    )


def resolve(cfg: Optional[Mapping[str, Any]], engine: str, area: Optional[Area] = None) -> RegionProfile:
    """The region a recipe names (``conus`` when it names none), refused for an engine it does not admit.

    A recipe with ``region: area`` takes the command line's ``--area`` (:func:`from_area`) and refuses to run
    without one.  With any other region an ``--area`` must lie inside that region (:func:`assert_area_in_region`)."""
    value = (cfg or {}).get("region")
    if value is None:  # no key, or an empty ``region:``
        value = "conus"
    if isinstance(value, str) and value == AREA_REGION:
        if area is None:
            raise RefusedInputError("RECIPE NEEDS AN AREA: its region is the command line's; pass --area "
                                    "(box:W,E,S,N, circle:LAT,LON,RADIUS_KM, cap:N|S,LAT or global)")
        from .locator import locator

        profile = from_area(area, locator((cfg or {}).get("observations") or {}))
    elif isinstance(value, Mapping):
        profile = from_mapping(value)
    elif isinstance(value, str) and value in BUILTIN:
        profile = BUILTIN[value]
    else:
        raise RefusedInputError(f"UNKNOWN REGION {value!r}: expected one of {sorted(BUILTIN)}, "
                                f"{AREA_REGION!r} or a region mapping")
    if engine not in profile.engines:
        raise RefusedInputError(f"REGION {profile.name!r} DOES NOT ADMIT --engine {engine}: it runs "
                                f"{list(profile.engines)}")
    if area is not None and profile.area is None:
        assert_area_in_region(area, profile)
    return profile


def assert_area_in_region(area: Area, profile: RegionProfile) -> None:
    """An ``--area`` given with a recipe that names a fixed region lies inside that region's box."""
    lat_lo, lat_hi = profile.lat_bounds_deg
    lon_lo, lon_hi = profile.lon_bounds_deg
    w, e, s, n = area.bounds_wesn()
    if area.crosses_dateline or area.full_longitude or not (lat_lo <= s and n <= lat_hi and lon_lo <= w
                                                            and e <= lon_hi):
        raise RefusedInputError(
            f"DOMAIN REFUSED: --area {area.spec} (bounds {area.bounds_text()}) is outside region {profile.name} "
            f"lat=[{lat_lo}, {lat_hi}], lon=[{lon_lo}, {lon_hi}]. {profile.refusal_reason}")


def assert_domain_and_radars(
    center_lat: float,
    center_lon: float,
    bounds_wesn: Tuple[float, float, float, float],
    profile: RegionProfile,
) -> List[Tuple[str, float, float, float, float]]:
    """The centre and the four corners of the bounds lie in the region, and its radar network covers the bounds.

    CONUS is upstream's own check, word for word (woof_rda.engines.fast.cycle_driver.assert_conus_domain_and_radars).
    Returns the covering radars (none without a network)."""
    if profile.name == "conus":
        from .engines.fast.cycle_driver import assert_conus_domain_and_radars

        return assert_conus_domain_and_radars(center_lat, center_lon, bounds_wesn,
                                              {"start_analysis": {"domain_guard": profile.domain_guard()}})
    lat_lo, lat_hi = profile.lat_bounds_deg
    lon_lo, lon_hi = profile.lon_bounds_deg
    w, e, s, n = bounds_wesn
    for label, lat, lon in (("center", center_lat, center_lon), ("SW corner", s, w), ("SE corner", s, e),
                            ("NW corner", n, w), ("NE corner", n, e)):
        if profile.area is not None:
            inside = profile.area.contains(lat, lon) if label == "center" else profile.area.in_bbox(lat, lon)
        else:
            inside = lat_lo <= lat <= lat_hi and lon_lo <= lon <= lon_hi
        if not inside:
            raise RefusedInputError(
                f"DOMAIN REFUSED: {label} ({lat:.3f}, {lon:.3f}) is outside region {profile.name} "
                f"lat=[{lat_lo}, {lat_hi}], lon=[{lon_lo}, {lon_hi}]. {profile.refusal_reason}"
            )
    if profile.radar_network is None:
        return []
    from .obs.nexrad_sites import ALL_SITES, NEXRAD_SITES, find_covering_radars_for_box

    # the built-in nexrad region searches every Level II WSR-88D (fork, A9); a region mapping the lower-48 table
    sites = ALL_SITES if profile.name == NEXRAD_REGION else NEXRAD_SITES
    covering = find_covering_radars_for_box(w, e, s, n, max_range_km=profile.radar_max_range_km, sites=sites)
    if len(covering) < profile.min_covering_radars:
        raise MissingDataError(
            f"NO RADAR IN RANGE: found {len(covering)} {profile.radar_network} sites within "
            f"{profile.radar_max_range_km:.0f} km of bounds [{w:.2f},{e:.2f},{s:.2f},{n:.2f}] "
            f"(minimum required: {profile.min_covering_radars}). {profile.refusal_reason}"
        )
    return covering


def forbidden_public_patterns(profile: RegionProfile) -> Tuple["re.Pattern[str]", ...]:
    """Upstream's public word guard plus the region's own words."""
    from .engines.fast.cycle_driver import FORBIDDEN_PUBLIC_PATTERNS

    return FORBIDDEN_PUBLIC_PATTERNS + tuple(re.compile(w, re.IGNORECASE) for w in profile.public_forbidden)


def scrub_failure_reason(reason: str, profile: RegionProfile) -> str:
    """A failure reason for public status.json: upstream's scrub (sanitize_public_failure_reason) runs in the status
    writer; outside CONUS the region's words are blanked first."""
    if profile.name == "conus":
        return reason
    out = reason
    for pat in forbidden_public_patterns(profile):
        out = pat.sub("[internal]", out)
    return out


def check_public_words(payload_text: str, context: str, profile: RegionProfile) -> None:
    """Upstream's site word guard (check_site_word_guard) with the region's words added."""
    from .engines.fast.cycle_driver import check_site_word_guard

    check_site_word_guard(payload_text, context)
    for word in profile.public_forbidden:
        m = re.search(word, payload_text, re.IGNORECASE)
        if m:
            raise RefusedInputError(f"SITE WORD GUARD VIOLATION in {context}: matched forbidden token {m.group(0)!r}")
