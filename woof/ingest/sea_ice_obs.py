"""Observed sea ice at the start: one reader for every start that wants it (opt-in).

Why this module exists
----------------------
Every atmosphere start took its sea ice from the forcing.  IFS open data carries no sea-ice
concentration and AIFS neither snow nor ice, so those starts borrow the same-cycle GFS ICEC; the
WRF route then rounds the fraction to 0/1 unless ``fractional_seaice = 1``; and the thickness the
woof ice owner starts from is a declared 1 m everywhere.  Nothing read an observed ice analysis.

What it does
------------
Rows of ``woof/data/surface_obs/sea-ice-sources.v1.toml`` name the daily passive-microwave
concentration analyses a start may take: EUMETSAT OSI SAF OSI-401 (10 km, CC BY 4.0) and the
NOAA/NSIDC climate data record (G10016 near-real-time, then G02202; 25 km, no constraints).  For
the analysis of the start's day (or up to ``lookback_days`` earlier), each hemisphere a target
point lies in is read through ``rw_netcdf`` (:mod:`woof.netcdf_bridge`), the point is projected
onto the file's own polar stereographic grid (its ellipsoid, true-scale latitude and central
meridian are read from the file's grid mapping), and the point takes the mean concentration of
the valid ocean pixels inside its own footprint (``floor(width / (2 * pixel))`` pixels each side
of the nearest one; a point narrower than a pixel takes the nearest).  Land, coast, pole-hole
and missing pixels are not ice and not water: a point with none valid in its footprint is not
covered (NaN), and its caller keeps the forcing's ice there.

Thickness
---------
No analysis here measures thickness.  :func:`observed_sea_ice` returns the thickness a start
should take on its ice, from one ladder (the rule agreed with the MPAS-Seaice start, X3):

1. the start's own ice thickness (``source_thickness_m``: the atmosphere start's ``icedepth``,
   IFS ``sithick``, GFS ``ICETK``) where it is finite and positive;
2. otherwise a hemisphere prior: 1.0 m in the Northern Hemisphere, 0.5 m in the Southern.

``thickness_source`` says per point which rung was taken.

Nothing here changes a default: a caller asks for it by name and records the receipt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import math
import os
from pathlib import Path
import sys
from typing import Mapping
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from woof.ingest.backend_contract import _sha256

SOURCES_TABLE = (Path(__file__).resolve().parent.parent / "data" / "surface_obs"
                 / "sea-ice-sources.v1.toml")
SCHEMA = "gpuwm-sea-ice-sources-v1"

#: The analyses a caller may name; ``off`` asks for nothing.
CHOICES = ("off", "osisaf", "nsidc")

#: The hemisphere thickness prior (X3's rule), metres.
NORTH_PRIOR_M = 1.0
SOUTH_PRIOR_M = 0.5

#: ``thickness_source`` codes.
THICKNESS_NONE, THICKNESS_SOURCE, THICKNESS_PRIOR = 0, 1, 2

#: Where analyses are kept: ``$WOOF_SURFACE_OBS_CACHE`` or ``~/.woof/cache/surface-obs`` (the same
#: cache the IMS lake-ice analyses use); a file placed there under its row's folder and its own name
#: is used without network access.
CACHE_ENV = "WOOF_SURFACE_OBS_CACHE"


@dataclass(frozen=True)
class SeaIceSource:
    id: str
    analysis: str
    hemisphere: str
    describes: str
    url: str
    sensors: tuple[str, ...]
    variable: str
    percent: bool
    valid_min: float
    valid_max: float
    valid_from: date
    pixel_m: float
    lookback_days: int
    licence: str
    citation: str

    def urls(self, day: date) -> tuple[str, ...]:
        return tuple(self.url.format(year=f"{day.year:04d}", month=f"{day.month:02d}",
                                     day=f"{day.day:02d}", sensor=sensor)
                     for sensor in self.sensors)


def load_sources(path: Path | None = None) -> tuple[SeaIceSource, ...]:
    import tomllib

    document = tomllib.loads(Path(path or SOURCES_TABLE).read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path or SOURCES_TABLE}: not a {SCHEMA} table")
    rows = []
    for raw in document.get("source", ()):
        if raw.get("analysis") not in CHOICES[1:]:
            raise ValueError(f"sea-ice source {raw.get('id')!r}: analysis {raw.get('analysis')!r} "
                             f"is not one of {CHOICES[1:]}")
        if raw.get("hemisphere") not in ("north", "south"):
            raise ValueError(f"sea-ice source {raw.get('id')!r}: hemisphere must be north or south")
        rows.append(SeaIceSource(
            id=str(raw["id"]), analysis=str(raw["analysis"]), hemisphere=str(raw["hemisphere"]),
            describes=str(raw["describes"]), url=str(raw["url"]),
            sensors=tuple(str(s) for s in raw.get("sensors", ("",))),
            variable=str(raw["variable"]), percent=bool(raw["percent"]),
            valid_min=float(raw["valid_min"]), valid_max=float(raw["valid_max"]),
            valid_from=date.fromisoformat(str(raw["valid_from"])),
            pixel_m=float(raw["pixel_m"]), lookback_days=int(raw["lookback_days"]),
            licence=str(raw["licence"]), citation=str(raw["citation"])))
    if not rows:
        raise ValueError(f"{path or SOURCES_TABLE}: the table has no rows")
    return tuple(rows)


def default_cache_root() -> Path:
    value = os.environ.get(CACHE_ENV, "").strip()
    return Path(value) if value else Path.home() / ".woof" / "cache" / "surface-obs"


def _download(url: str, destination: Path, *, opener, timeout_s: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + f".part{os.getpid()}")
    try:
        request = Request(url, headers={"User-Agent": "gpuwm-sea-ice"})
        with opener(request, timeout=timeout_s) as response, partial.open("wb") as stream:
            while block := response.read(1 << 20):
                stream.write(block)
        with partial.open("rb") as stream:
            magic = stream.read(8)
        if not (magic.startswith(b"\x89HDF") or magic.startswith(b"CDF")):
            raise ValueError(f"{url} did not answer with a NetCDF file")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


@dataclass(frozen=True)
class AcquiredAnalysis:
    source: SeaIceSource
    path: Path
    sha256: str
    day: date
    url: str

    def identity(self) -> dict[str, object]:
        return {"provider": self.source.id, "describes": self.source.describes,
                "analysis_day": self.day.isoformat(), "file": self.path.name, "sha256": self.sha256,
                "url": self.url, "licence": self.source.licence, "citation": self.source.citation}


def acquire(rows, valid_time: datetime, *, cache_root: Path | None = None, opener=urlopen,
            timeout_s: float = 60.0) -> tuple[AcquiredAnalysis | None, list[str]]:
    """The newest file of ``rows`` (in order) valid on or before ``valid_time``'s day, or why none."""

    root = Path(cache_root) if cache_root is not None else default_cache_root()
    start = date(valid_time.year, valid_time.month, valid_time.day)
    attempts: list[str] = []
    offline = False
    for row in rows:
        for back in range(row.lookback_days + 1):
            day = start - timedelta(days=back)
            if day < row.valid_from:
                attempts.append(f"{row.id}: {day} precedes the archive ({row.valid_from})")
                break
            for url in row.urls(day):
                target = root / row.id / Path(url).name
                if target.is_file():
                    return AcquiredAnalysis(row, target, _sha256(target), day, url), attempts
            if offline:
                continue
            for url in row.urls(day):
                target = root / row.id / Path(url).name
                try:
                    _download(url, target, opener=opener, timeout_s=timeout_s)
                except HTTPError as error:
                    attempts.append(f"{url}: HTTP {error.code}")
                    continue
                except (URLError, TimeoutError, ConnectionError, OSError, ValueError, HTTPException) as error:
                    attempts.append(f"{url}: {error}")
                    if isinstance(error, (URLError, TimeoutError, ConnectionError)):
                        offline = True
                        break
                    continue
                return AcquiredAnalysis(row, target, _sha256(target), day, url), attempts
    return None, attempts


@dataclass(frozen=True)
class PolarGrid:
    """A polar stereographic grid as the file declares it (metres, cell centres)."""

    a: float
    b: float
    true_lat: float          # degrees, signed: the hemisphere
    central_lon: float       # degrees
    x: np.ndarray            # (nx,) centres, metres, increasing or decreasing
    y: np.ndarray            # (ny,)

    def project(self, lat_deg, lon_deg):
        """Snyder (1987) eqs. 21-33..21-36 on the ellipsoid; ``(x, y)`` metres."""

        a, b = self.a, self.b
        e = math.sqrt(1.0 - (b * b) / (a * a))
        south = self.true_lat < 0.0
        sign = -1.0 if south else 1.0
        phi = np.radians(sign * np.asarray(lat_deg, dtype=np.float64))
        lam = np.radians(sign * np.asarray(lon_deg, dtype=np.float64))
        lam0 = math.radians(sign * self.central_lon)
        phic = math.radians(sign * self.true_lat)

        def t_of(p):
            s = np.sin(p)
            return np.tan(np.pi / 4.0 - p / 2.0) / ((1.0 - e * s) / (1.0 + e * s)) ** (e / 2.0)

        tc = float(t_of(np.float64(phic)))
        mc = math.cos(phic) / math.sqrt(1.0 - (e * math.sin(phic)) ** 2)
        rho = a * mc * t_of(phi) / tc
        x = rho * np.sin(lam - lam0)
        y = -rho * np.cos(lam - lam0)
        return (-x, -y) if south else (x, y)


def _metres(variable) -> np.ndarray:
    values = np.asarray(variable[:], dtype=np.float64)
    units = str(getattr(variable, "units", "m")).strip().lower()
    return values * 1000.0 if units in ("km", "kilometers", "kilometres") else values


def read_analysis(path: Path, source: SeaIceSource) -> tuple[np.ndarray, PolarGrid]:
    """``(fraction (ny, nx) in [0, 1], NaN where not a valid ocean pixel; grid)``."""

    from woof.netcdf_bridge import open_dataset

    dataset = open_dataset(path)
    variable = dataset.variables[source.variable]
    values = np.asarray(variable[:], dtype=np.float64)
    if values.ndim == 3:
        values = values[0]
    if values.ndim != 2:
        raise ValueError(f"{path}: {source.variable} is not a 2-D field")
    mapping_name = str(variable.getncattr("grid_mapping"))
    mapping = dataset.variables[mapping_name]
    attrs = {name: mapping.getncattr(name) for name in mapping.ncattrs()}
    if attrs.get("grid_mapping_name") != "polar_stereographic":
        raise ValueError(f"{path}: grid mapping {attrs.get('grid_mapping_name')!r} is not polar_stereographic")
    a = float(attrs["semi_major_axis"])
    if "semi_minor_axis" in attrs:
        b = float(attrs["semi_minor_axis"])
    else:
        b = a * (1.0 - 1.0 / float(attrs["inverse_flattening"]))
    true_lat = float(attrs.get("standard_parallel", attrs.get("latitude_of_projection_origin")))
    if (true_lat < 0.0) != (source.hemisphere == "south"):
        raise ValueError(f"{path}: true-scale latitude {true_lat} is not in the row's {source.hemisphere} hemisphere")
    if float(attrs.get("false_easting", 0.0)) or float(attrs.get("false_northing", 0.0)):
        raise ValueError(f"{path}: false easting/northing are not read")
    names = [d for d in variable.dimensions if d != "time"]
    x = _metres(dataset.variables[names[-1]])
    y = _metres(dataset.variables[names[-2]])
    if values.shape != (y.size, x.size):
        raise ValueError(f"{path}: {source.variable} {values.shape} is not ({y.size}, {x.size})")
    grid = PolarGrid(a=a, b=b, true_lat=true_lat,
                     central_lon=float(attrs["straight_vertical_longitude_from_pole"]), x=x, y=y)
    ok = np.isfinite(values) & (values >= source.valid_min) & (values <= source.valid_max)
    fraction = np.where(ok, values / (100.0 if source.percent else 1.0), np.nan)
    return np.clip(fraction, 0.0, 1.0), grid


_MICRO = 1_000_000


def sample_on_points(fraction: np.ndarray, grid: PolarGrid, lat_deg, lon_deg, width_m):
    """Mean valid fraction in each point's footprint (summed-area table); ``(mean, found)``."""

    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    width = np.broadcast_to(np.asarray(width_m, dtype=np.float64), lat.shape)
    px, py = grid.project(lat, lon)
    dx = float(grid.x[1] - grid.x[0])
    dy = float(grid.y[1] - grid.y[0])
    ny, nx = fraction.shape
    col = np.rint((px - grid.x[0]) / dx).astype(np.int64)
    row = np.rint((py - grid.y[0]) / dy).astype(np.int64)
    inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
    half_x = np.floor(width / (2.0 * abs(dx))).astype(np.int64)
    half_y = np.floor(width / (2.0 * abs(dy))).astype(np.int64)
    valid = np.isfinite(fraction)
    # Integer micro-fractions, so a box's sum is exact: an all-water box is exactly 0
    # and an all-ice box exactly 1 (a float table leaves 1e-11 residues next to ice).
    total = np.zeros((ny + 1, nx + 1), dtype=np.int64)
    total[1:, 1:] = np.rint(np.where(valid, np.clip(fraction, 0.0, 1.0), 0.0) * _MICRO).astype(np.int64) \
        .cumsum(0).cumsum(1)
    count = np.zeros((ny + 1, nx + 1), dtype=np.int64)
    count[1:, 1:] = valid.cumsum(0, dtype=np.int64).cumsum(1)
    r0, r1 = np.clip(row - half_y, 0, ny), np.clip(row + half_y + 1, 0, ny)
    c0, c1 = np.clip(col - half_x, 0, nx), np.clip(col + half_x + 1, 0, nx)

    def box(table):
        return table[r1, c1] - table[r0, c1] - table[r1, c0] + table[r0, c0]

    n = np.where(inside, box(count), 0)
    found = n > 0
    return np.where(found, box(total) / (np.where(found, n, 1) * _MICRO), np.nan), found


def thickness_ladder(lat_deg, source_thickness_m=None):
    """``(thickness m, thickness_source codes)`` per point: the start's own, else the hemisphere prior."""

    lat = np.asarray(lat_deg, dtype=np.float64)
    prior = np.where(lat >= 0.0, NORTH_PRIOR_M, SOUTH_PRIOR_M)
    code = np.full(lat.shape, THICKNESS_PRIOR, dtype=np.uint8)
    if source_thickness_m is None:
        return prior, code
    own = np.broadcast_to(np.asarray(source_thickness_m, dtype=np.float64), lat.shape)
    usable = np.isfinite(own) & (own > 0.0)
    return np.where(usable, own, prior), np.where(usable, THICKNESS_SOURCE, code).astype(np.uint8)


@dataclass(frozen=True)
class SeaIceStart:
    """Observed ice for the points asked about.

    ``fraction`` in [0, 1], NaN where no analysis covered the point (keep the start's own ice
    there); ``thickness_m`` and ``thickness_source`` from :func:`thickness_ladder` (meaningful
    where there is ice); ``receipt`` names the files, their licences and the counts.
    """

    fraction: np.ndarray
    thickness_m: np.ndarray
    thickness_source: np.ndarray
    receipt: Mapping[str, object] = field(default_factory=dict)


def observed_sea_ice(valid_time: datetime, lat_deg, lon_deg, *, cell_width_m, source: str = "osisaf",
                     source_thickness_m=None, cache_root: Path | None = None, opener=urlopen,
                     sources: tuple[SeaIceSource, ...] | None = None) -> SeaIceStart:
    """Observed sea-ice concentration and a thickness prior on arbitrary points.

    ``lat_deg``/``lon_deg`` are any-shape arrays; ``cell_width_m`` is each point's grid spacing
    (a number or an array).  ``source`` is ``"osisaf"`` or ``"nsidc"``.  An analysis that cannot be
    read leaves the points uncovered and the receipt says why; it never raises for that.
    """

    if source not in CHOICES[1:]:
        raise ValueError(f"sea-ice analysis {source!r} is not one of {', '.join(CHOICES[1:])}")
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    width = np.broadcast_to(np.asarray(cell_width_m, dtype=np.float64), lat.shape)
    fraction = np.full(lat.shape, np.nan)
    rows = [row for row in (sources if sources is not None else load_sources()) if row.analysis == source]
    receipt: dict[str, object] = {"analysis": source, "hemispheres": {}}
    for hemisphere in ("north", "south"):
        points = (lat >= 0.0) if hemisphere == "north" else (lat < 0.0)
        if not points.any():
            continue
        candidates = tuple(row for row in rows if row.hemisphere == hemisphere)
        acquired, attempts = acquire(candidates, valid_time, cache_root=cache_root, opener=opener)
        if acquired is None:
            reason = "; ".join(attempts[-4:]) if attempts else "no source row answered"
            receipt["hemispheres"][hemisphere] = {"analysis": f"none: {reason}"}
            print(f"warning: sea ice: no {source} {hemisphere}ern-hemisphere analysis could be read "
                  f"({reason}); those points keep the start's own ice", file=sys.stderr, flush=True)
            continue
        try:
            values, grid = read_analysis(acquired.path, acquired.source)
            mean, found = sample_on_points(values, grid, lat[points], lon[points], width[points])
        except Exception as error:  # a broken file falls back loudly, never stops a start
            receipt["hemispheres"][hemisphere] = {**acquired.identity(),
                                                  "analysis": f"none: {type(error).__name__}: {error}"}
            print(f"warning: sea ice: {acquired.path} could not be read ({error}); those points keep "
                  "the start's own ice; the file is removed from the cache", file=sys.stderr, flush=True)
            acquired.path.unlink(missing_ok=True)  # a truncated download must not stand in next time
            continue
        part = fraction[points]
        part[found] = mean[found]
        fraction[points] = part
        receipt["hemispheres"][hemisphere] = {
            **acquired.identity(),
            "points": int(points.sum()),
            "points_covered": int(found.sum()),
            "points_with_ice": int(np.count_nonzero(mean[found] > 0.0)),
        }
    thickness, code = thickness_ladder(lat, source_thickness_m)
    ice = np.isfinite(fraction) & (fraction > 0.0)
    receipt["thickness"] = {
        "ladder": ["the start's own thickness where finite and > 0",
                   f"hemisphere prior {NORTH_PRIOR_M} m north / {SOUTH_PRIOR_M} m south"],
        "ice_points_from_source": int(np.count_nonzero(ice & (code == THICKNESS_SOURCE))),
        "ice_points_from_prior": int(np.count_nonzero(ice & (code == THICKNESS_PRIOR))),
    }
    return SeaIceStart(fraction=fraction, thickness_m=thickness, thickness_source=code, receipt=receipt)


#: The WRF-route switch: ``osisaf`` or ``nsidc`` asks for an analysis; unset or ``off`` asks for nothing.
FIELDS_ENV = "WOOF_SEA_ICE_ANALYSIS"

#: The skin temperature cap of a cell the analysis newly freezes, K: the ice-column base real.exe's
#: adjust_for_seaice_post builds (as woof.ingest.lake_ice caps an observed-frozen lake).
NEW_ICE_SKIN_CAP_K = 271.4


def field_choice() -> str:
    value = os.environ.get(FIELDS_ENV, "").strip().lower() or "off"
    if value not in CHOICES:
        raise ValueError(f"{FIELDS_ENV}={value!r} must be one of {', '.join(CHOICES)}")
    return value


#: The default (user decision 2026-12-17): with ``WOOF_SEA_ICE_ANALYSIS`` unset, a correct-mode run
#: starts its ice from the observed analysis (OSI SAF, then NSIDC where OSI SAF has no file), and a
#: start no analysis answers keeps the forcing's ice with a logged note.  ``off`` restores the old
#: start (the forcing's fraction, rounded at the LSM's threshold); an explicit ``osisaf`` or ``nsidc``
#: names one analysis only.  Exact mode (``GPUWM_WRF_EXACT=1``, or a run with ``seaice_prognostic``
#: off, as ``physics.mode = exact`` sets it) keeps WRF's own start.
DEFAULT_CHAIN = ("osisaf", "nsidc")

#: Open-sea cells equatorward of this latitude cannot hold ice (the Bohai Sea, 37-41 N, is the lowest
#: iced water), so a default start whose open sea lies wholly below it fetches nothing.
ICE_POSSIBLE_LATITUDE = 35.0


def default_on_for(cfg) -> bool:
    """Whether a run's start takes the observed sea ice by default: correct mode with the prognostic ice."""

    from woof import correct_mode
    return (not correct_mode.STRICT) and bool(getattr(cfg, "seaice_prognostic", False))


def apply_observed_sea_ice(fields, *, context, landmask=None, lake_mask=None, source: str | None = None,
                           default_on: bool = False):
    """Observed sea-ice fraction in a metgrid field set, on the open-sea cells an analysis covers.

    The WRF-route seam (:func:`woof.ingest.ruc_soil.preprocess_land_surface_soil`) calls this before
    any land model reconciles its ice, so the fraction then goes the way the forcing's would: rounded
    to 0/1 at 0.5, or kept under ``fractional_seaice = 1``.  ``source`` defaults to
    ``$WOOF_SEA_ICE_ANALYSIS``; unset, ``default_on`` (:func:`default_on_for`) asks for
    :data:`DEFAULT_CHAIN` and anything else for nothing.  Lakes keep their own ice
    (woof.ingest.lake_ice); land is never touched.  A cell the analysis newly freezes has its skin
    capped at 271.4 K.  Returns ``(fields, receipt)``; ``fields`` is the input mapping itself when
    nothing changed.  A start no analysis covers is logged and keeps the forcing's ice; it never fails.
    """

    if source is not None:
        chain, defaulted = (source,), False
    elif os.environ.get(FIELDS_ENV, "").strip():
        chain, defaulted = (field_choice(),), False
    else:
        chain, defaulted = (DEFAULT_CHAIN if default_on else ("off",)), True
    if chain == ("off",):
        return fields, {"analysis": "off"}
    label = "default" if defaulted else chain[0]
    if context is None:
        return fields, {"analysis": f"none ({label}): this route passed no domain context"}
    from woof.ingest.snow_analysis import _cell_spacing_m
    from woof.ingest.soil import _host

    lat = np.asarray(context.latitude, dtype=np.float64)
    lon = np.asarray(context.longitude, dtype=np.float64)
    land_source = landmask if landmask is not None else fields.get("LANDMASK", fields.get("LANDSEA"))
    if land_source is None:
        return fields, {"analysis": f"none ({label}): no land mask to tell the sea from the land"}
    sea = _host(land_source) < 0.5
    if lake_mask is not None:
        sea &= ~_host(lake_mask).astype(bool)
    if not sea.any():
        return fields, {"analysis": f"none ({label}): the domain has no open-sea cells"}
    if defaulted and not (np.abs(lat[sea]) >= ICE_POSSIBLE_LATITUDE).any():
        return fields, {"analysis": f"none (default): no open-sea cell poleward of {ICE_POSSIBLE_LATITUDE:g} degrees"}
    spacing = _cell_spacing_m(lat, lon)
    tried = []
    for choice in chain:
        observed = observed_sea_ice(context.valid_time, lat[sea], lon[sea], cell_width_m=spacing, source=choice)
        covered = np.zeros(lat.shape, bool)
        fraction = np.zeros(lat.shape)
        covered[sea] = np.isfinite(observed.fraction)
        fraction[sea] = np.nan_to_num(observed.fraction)
        receipt = {"analysis": choice, **observed.receipt, "sea_cells": int(sea.sum()),
                   "sea_cells_covered": int(covered.sum())}
        if defaulted:
            receipt["by_default"] = True
            if tried:
                receipt["fell_back_from"] = list(tried)
        if covered.any():
            break
        tried.append(choice)
    if not covered.any():
        if defaulted:
            print(f"note: sea ice: no {' or '.join(chain)} analysis covers this start; it keeps the forcing's "
                  f"ice ({FIELDS_ENV}=off silences this)", file=sys.stderr, flush=True)
        return fields, receipt
    out = dict(fields)
    names = [name for name in ("XICE", "SEAICE") if name in out] or ["SEAICE"]
    before = None
    for name in names:
        template = out.get(name)
        host = np.zeros(lat.shape) if template is None else _host(template).astype(np.float64).copy()
        if before is None and template is not None:
            before = host.copy()
        host[covered] = fraction[covered]
        if template is None:
            out[name] = host
        else:
            out[name] = host.astype(getattr(template, "dtype", np.float64))
    before = np.zeros(lat.shape) if before is None else before
    newly = covered & (fraction >= 0.5) & (before < 0.5)
    if "SKINTEMP" in out and newly.any():
        skin = _host(out["SKINTEMP"]).astype(np.float64).copy()
        capped = newly & (skin > NEW_ICE_SKIN_CAP_K)
        skin[capped] = NEW_ICE_SKIN_CAP_K
        out["SKINTEMP"] = skin.astype(getattr(fields["SKINTEMP"], "dtype", np.float64))
        receipt["skin_capped_cells"] = int(capped.sum())
    receipt.update(
        fields_written=names,
        ice_area_fraction_before=round(float(before[covered].mean()), 4),
        ice_area_fraction_after=round(float(fraction[covered].mean()), 4),
        cells_newly_ice_at_half=int(newly.sum()),
        cells_no_longer_ice_at_half=int(np.count_nonzero(covered & (fraction < 0.5) & (before >= 0.5))))
    print(f"note: sea ice: {choice}{' (default)' if defaulted else ''} on {int(covered.sum())} of {int(sea.sum())} open-sea cell(s); mean "
          f"ice fraction there {receipt['ice_area_fraction_before']} -> {receipt['ice_area_fraction_after']}",
          file=sys.stderr, flush=True)
    return out, receipt


__all__ = ["CHOICES", "NORTH_PRIOR_M", "SOUTH_PRIOR_M", "PolarGrid", "SeaIceSource", "SeaIceStart",
           "DEFAULT_CHAIN", "ICE_POSSIBLE_LATITUDE", "THICKNESS_NONE", "THICKNESS_PRIOR", "THICKNESS_SOURCE", "acquire", "apply_observed_sea_ice",
           "default_on_for", "field_choice", "load_sources",
           "observed_sea_ice", "read_analysis", "sample_on_points", "thickness_ladder"]
