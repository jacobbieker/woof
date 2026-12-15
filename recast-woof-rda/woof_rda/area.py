"""The area a WOOF-RDA run covers, given on the command line (fork; "RDA anywhere", item A1).

``--area`` takes one of:

* ``box:W,E,S,N``: a longitude/latitude box in degrees.  ``W > E`` is a box across the 180th meridian
  (``box:170,-170,-10,10`` is 20 degrees wide);
* ``circle:LAT,LON,RADIUS_KM``: every point within RADIUS_KM (great-circle) of the centre;
* ``cap:N,LAT`` or ``cap:S,LAT``: the polar cap poleward of latitude LAT (``cap:S,60`` and ``cap:S,-60`` are the
  same cap);
* ``global``: the whole sphere.

An area gives the run its centre, its W,E,S,N bounding box (the window the observation builders read and the maps
are drawn in) and the region profile of a recipe with ``region: area`` (:func:`woof_rda.regions.from_area`).

Not every area runs on every recipe.  Upstream's regional 4dvar engine places observations on the mesh with a
planar longitude/latitude tree, which does not wrap at the 180th meridian and degenerates near the poles, so with
that locator an area across the 180th meridian, spanning every longitude or poleward of :data:`PLANAR_MAX_ABS_LAT`
is refused by name (:meth:`Area.regional_refusal`).  A recipe with ``observations.locator: spherical``
(:mod:`woof_rda.locator`, item A2) runs them; ``woof rda run --area`` takes the fork's spherical any-area recipe for
such an area by itself (:attr:`Area.needs_spherical`).  A global area is the global 4D-Var's:
``woof rda run --engine 4dvar --area global`` runs it on one device (:mod:`woof_rda.global_run`, item A5).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .errors import RefusedInputError

KINDS = ("box", "circle", "cap", "global")

#: Mean earth radius (km) for the circle's great-circle distance.
EARTH_RADIUS_KM = 6371.0

#: Poleward of this latitude the planar observation locator is refused (the engine's spherical synoptic B
#: switches on at the same latitude, woof_rda.engines.fourdvar.global_vr_support.spans_dateline_or_high_lat).
PLANAR_MAX_ABS_LAT = 68.0


def _wrap(lon: float) -> float:
    """Longitude in [-180, 180)."""
    return ((float(lon) + 180.0) % 360.0) - 180.0


def _floats(text: str, n: int, spec: str) -> Tuple[float, ...]:
    try:
        vals = tuple(float(v) for v in text.split(","))
    except ValueError as exc:
        raise RefusedInputError(f"INVALID --area {spec!r}: expected numbers ({exc})") from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise RefusedInputError(f"INVALID --area {spec!r}: expected {n} finite comma-separated numbers")
    return vals


@dataclass(frozen=True)
class Area:
    """One area (module docstring).  ``west``..``north`` is its bounding box; ``west > east`` crosses 180."""

    kind: str
    spec: str
    west: float
    east: float
    south: float
    north: float
    center_lat: float
    center_lon: float
    radius_km: Optional[float] = None

    @property
    def crosses_dateline(self) -> bool:
        return self.kind != "global" and self.west > self.east

    @property
    def full_longitude(self) -> bool:
        return self.kind in ("cap", "global") or (self.west == -180.0 and self.east == 180.0)

    @property
    def max_abs_lat(self) -> float:
        return max(abs(self.south), abs(self.north))

    @property
    def needs_spherical(self) -> bool:
        """The planar locator refuses this area and the spherical one runs it."""
        return self.kind != "global" and self.regional_refusal("planar") is not None

    def bounds_wesn(self) -> Tuple[float, float, float, float]:
        return self.west, self.east, self.south, self.north

    def bounds_text(self) -> str:
        return ",".join(f"{v:g}" for v in self.bounds_wesn())

    def center_text(self) -> str:
        return f"{self.center_lat:g},{self.center_lon:g}"

    def in_bbox(self, lat: float, lon: float) -> bool:
        """The point lies in the bounding box (longitude by wrap, so a box across 180 works)."""
        if not (self.south <= lat <= self.north):
            return False
        if self.full_longitude:
            return True
        span = (self.east - self.west) % 360.0
        return ((_wrap(lon) - self.west) % 360.0) <= span + 1e-9

    def contains(self, lat: float, lon: float) -> bool:
        """The point lies in the area (for a circle: within its radius)."""
        if self.kind == "circle":
            return great_circle_km(self.center_lat, self.center_lon, lat, lon) <= float(self.radius_km) + 1e-6
        return self.in_bbox(lat, lon)

    def regional_refusal(self, locator: str = "planar") -> Optional[str]:
        """Why the regional 4dvar engine with this observation locator (:mod:`woof_rda.locator`) cannot run this
        area, or None when it can."""
        if self.kind == "global":
            return ("a global area is the global 4D-Var's (`woof rda run --engine 4dvar --area global`, "
                    "woof_rda.global_run: the single-device native_15km_8gpu_4dvar driver), not the regional engine's")
        if locator == "spherical":
            return None
        if self.full_longitude:
            return ("the area spans every longitude, and the regional engine's observation locator is a planar "
                    "longitude/latitude tree that does not wrap at the 180th meridian")
        if self.crosses_dateline:
            return ("the area crosses the 180th meridian, and the regional engine's observation locator is a "
                    "planar longitude/latitude tree that does not wrap there")
        if self.max_abs_lat > PLANAR_MAX_ABS_LAT:
            return (f"the area reaches latitude {self.max_abs_lat:g} (beyond {PLANAR_MAX_ABS_LAT:g}), where the "
                    "regional engine's planar longitude/latitude observation locator degenerates")
        return None

    def as_receipt(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"kind": self.kind, "spec": self.spec, "bounds_wesn": list(self.bounds_wesn()),
                               "center": [self.center_lat, self.center_lon]}
        if self.radius_km is not None:
            out["radius_km"] = self.radius_km
        return out


def great_circle_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return EARTH_RADIUS_KM * math.acos(max(-1.0, min(1.0, c)))


def _box(spec: str, body: str) -> Area:
    w, e, s, n = _floats(body, 4, spec)
    if not (-90.0 <= s < n <= 90.0):
        raise RefusedInputError(f"INVALID --area {spec!r}: expected -90 <= S < N <= 90")
    if not (-180.0 <= w <= 180.0 and -180.0 <= e <= 180.0) or w == e:
        raise RefusedInputError(f"INVALID --area {spec!r}: expected W and E in [-180, 180], W != E "
                                "(W > E is a box across the 180th meridian)")
    if w == -180.0 and e == 180.0:
        clon = 0.0
    else:
        clon = _wrap(w + ((e - w) % 360.0) / 2.0)
    return Area("box", spec, w, e, s, n, (s + n) / 2.0, clon)


def _circle(spec: str, body: str) -> Area:
    lat, lon, r = _floats(body, 3, spec)
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise RefusedInputError(f"INVALID --area {spec!r}: expected LAT in [-90, 90] and LON in [-180, 180]")
    if not (0.0 < r < math.pi * EARTH_RADIUS_KM / 2.0):
        raise RefusedInputError(f"INVALID --area {spec!r}: expected 0 < RADIUS_KM < "
                                f"{math.pi * EARTH_RADIUS_KM / 2.0:.0f} (a quarter of the globe; use global)")
    d = r / EARTH_RADIUS_KM                      # angular radius (rad)
    dlat = math.degrees(d)
    s, n = max(-90.0, lat - dlat), min(90.0, lat + dlat)
    sin_ratio = math.sin(d) / max(math.cos(math.radians(lat)), 1e-12)
    if s <= -90.0 or n >= 90.0 or sin_ratio >= 1.0:
        w, e = -180.0, 180.0                     # the circle holds a pole: every longitude
    else:
        dlon = math.degrees(math.asin(sin_ratio))
        w, e = _wrap(lon - dlon), _wrap(lon + dlon)
        if lon + dlon == 180.0:
            e = 180.0
    return Area("circle", spec, w, e, s, n, lat, lon, radius_km=r)


def _cap(spec: str, body: str) -> Area:
    parts = body.split(",")
    if len(parts) != 2 or parts[0].strip().upper() not in ("N", "S"):
        raise RefusedInputError(f"INVALID --area {spec!r}: expected cap:N,LAT or cap:S,LAT")
    (lat,) = _floats(parts[1], 1, spec)
    edge = abs(lat)
    if not (0.0 < edge < 90.0):
        raise RefusedInputError(f"INVALID --area {spec!r}: expected 0 < |LAT| < 90")
    if parts[0].strip().upper() == "N":
        return Area("cap", spec, -180.0, 180.0, edge, 90.0, 90.0, 0.0)
    return Area("cap", spec, -180.0, 180.0, -90.0, -edge, -90.0, 0.0)


def parse(spec: str) -> Area:
    """An :class:`Area` from ``--area`` text (module docstring), or a refusal naming what is wrong."""
    text = str(spec or "").strip()
    if text.lower() == "global":
        return Area("global", text, -180.0, 180.0, -90.0, 90.0, 0.0, 0.0)
    kind, sep, body = text.partition(":")
    kind = kind.strip().lower()
    if not sep or kind not in ("box", "circle", "cap"):
        raise RefusedInputError(f"INVALID --area {spec!r}: expected box:W,E,S,N, circle:LAT,LON,RADIUS_KM, "
                                "cap:N|S,LAT or global")
    return {"box": _box, "circle": _circle, "cap": _cap}[kind](text, body)


def regional(spec: str, locator: str = "planar") -> Area:
    """An area the regional engines can run with this observation locator, or a refusal naming why not
    (:meth:`Area.regional_refusal`)."""
    area = parse(spec)
    why = area.regional_refusal(locator)
    if why:
        raise RefusedInputError(f"AREA NOT SUPPORTED ({area.spec}): {why}")
    return area


def builder_bounds(bounds: Optional[str], area_spec: Optional[str], *,
                   wraps: bool = False) -> Tuple[float, float, float, float]:
    """The W,E,S,N window of an observation builder from ``--bounds`` or ``--area`` (exactly one).

    A builder that takes longitudes modulo 360 (``wraps``, the WIS2 builder) gets an area across the 180th meridian
    as ``W, E + 360`` and one over every longitude as ``-180, 180``; any other builder refuses those and areas
    poleward of :data:`PLANAR_MAX_ABS_LAT` by name (:attr:`Area.needs_spherical`)."""
    if (bounds is None) == (area_spec is None):
        raise RefusedInputError("pass exactly one of --bounds W,E,S,N or --area")
    if area_spec is not None:
        area = regional(area_spec, "spherical")
        if area.needs_spherical and not wraps:
            raise RefusedInputError(f"AREA NOT SUPPORTED ({area.spec}) by this builder: its longitude/latitude "
                                    "grid does not cross the 180th meridian or reach the poles")
        if area.full_longitude or area.crosses_dateline:
            if area.crosses_dateline:
                return area.west, area.east + 360.0, area.south, area.north
            return -180.0, 180.0, area.south, area.north
        return area.bounds_wesn()
    from .obs.mtg import _bounds

    return _bounds(bounds)
