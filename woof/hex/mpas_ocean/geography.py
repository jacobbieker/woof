"""Ocean mesh geography (plan S1a): where an ocean mesh needs resolution, whether it is fit to run,
and what time steps it allows.

THREE PARTS, all CPU, all deterministic (no randomness, fixed-order reductions over NumPy arrays):

* **Density builders** for the hex mesh generator.  Each returns a
  :class:`woof.hex.density.DensitySource`; :func:`ocean_density` paints them with ``min`` and puts the
  result through ``density.py``'s one gradient limiter, so a coast or a strait is graded outward
  exactly as an energy corridor is.  The raster then feeds ``woof mesh --density-raster`` unchanged.

  - :func:`coast_source`: ``fine_km`` within ``within_km`` of the coastline, on the ocean side.  The
    coastline is the wet/dry boundary of the bathymetry itself (ETOPO 2022 or GEBCO through
    ``tools/fetch_mpas_ocean_init_data.py``), so the mesh, its cull and its bathymetry agree on one
    shoreline.
  - :func:`slope_source`: the topographic length ``L = H / |grad H|``; spacing ``L / cells_per_scale``
    clipped to ``[fine_km, coarse_km]``.  Continental slopes and seamount flanks refine; flat abyssal
    plains and shelves do not.  The ocean analogue of :func:`woof.hex.density.terrain_from_dem`.
  - :func:`rossby_source`: Rossby-radius scaling.  ``method="rrs"`` is MPAS-Tools'
    ``RRS_CellWidthVsLat`` (``mesh_definition_tools.py``, BSD: ``h = pole / ((1 - g) sin^4|lat| + g)^(1/4)``
    with ``g = (pole / eq)^4``), the E3SM RRS family's latitude law.  ``method="physical"`` is
    Hallberg (2013)'s ``Ld = c / sqrt(f^2 + 2 beta c)`` with ``c = N H / pi``, ``cells_per_radius``
    cells per ``Ld``, clipped.  ``N`` is a constant (default ``2.5e-3 s^-1``): a heuristic, NOT MEASURED
    against a climatology; it says what "the Rossby radius" means for this builder and nothing more.
  - :func:`strait_sources`: one corridor per strait of a table (:func:`load_straits`; the shipped
    ``data/straits.v1.json`` or a file of the same schema): spacing ``width_km / n_across`` within
    ``width_km`` of the strait's axis, ``n_across >= 3`` by default and ``>= 1`` only for a strait the
    table declares ``critical`` (a passage kept open by the cull, plan S1b).

* **Ocean mesh-quality gates** (:func:`mesh_quality`, plan section 2.3), on top of the generator's own:
  min Delaunay triangle quality ``>= 0.6``; edge orthogonality ``|cos(angle(dcEdge, dvEdge))| < 0.05``;
  neighbour spacing ratio ``<= 1.15``; no ocean cell with one ocean neighbour unless it is a declared
  critical-passage cell.

* **The CFL report** (:func:`cfl_report`, ``woof hex ocean cfl MESH``): the binding cell of the
  barotropic (``dcEdge / sqrt(g H)``), internal-wave and advective limits, the E3SM rule of thumb
  (about 30 s of ``config_dt`` per km of the smallest cell), suggested ``config_dt`` and
  ``config_btr_dt``, the barotropic subcycle count, and whether split-implicit is recommended
  (smallest cells <= 2 km over water deeper than 1000 m; Lane B E4, not ported yet).

Every heuristic constant here is named and documented as one; none of this touches a model's
numerics, so exact mode is unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from woof.hex import density as dens

#: ``density.py``'s sphere (``rw-mpas`` ``EARTH_RADIUS_M``).
EARTH_RADIUS_KM = dens.EARTH_RADIUS_KM
#: The MPAS sphere (m) a unit-sphere grid is scaled to.
MPAS_SPHERE_RADIUS_M = 6371229.0
#: MPAS-Ocean's gravity (``mpas_constants.F`` ``gravity``).
GRAVITY = 9.80616
#: MPAS-Ocean's ``omega`` (``mpas_constants.F``).
OMEGA = 7.29212e-5
#: The shipped strait table.
STRAITS_PATH = Path(__file__).resolve().parent / "data" / "straits.v1.json"
STRAITS_SCHEMA = "woof-hex.ocean-straits.v1"
QUALITY_SCHEMA = "woof-hex.ocean-mesh-quality.v1"
CFL_SCHEMA = "woof-hex.ocean-cfl.v1"

#: Heuristics, NOT MEASURED against any ocean run (each says what the default means, nothing more).
DEFAULT_BRUNT_VAISALA = 2.5e-3        # s^-1, the physical Rossby builder's constant N
DEFAULT_CELLS_PER_RADIUS = 2.0        # Hallberg (2013): two cells per Ld resolve eddies
DEFAULT_CELLS_PER_SCALE = 4.0         # cells per topographic length H / |grad H|
DEFAULT_MIN_DEPTH_M = 20.0            # shallower water does not drive the slope builder
DEFAULT_N_ACROSS = 3
DEFAULT_U_MAX = 2.0                   # m/s, advective speed the CFL report assumes
DEFAULT_C_INTERNAL = 3.0              # m/s, first baroclinic gravity-wave speed (upper end)
DEFAULT_SECONDS_PER_KM = 30.0         # E3SM's rule of thumb for config_dt
DEFAULT_SAFETY = 0.5                  # fraction of a raw CFL limit to suggest
DEFAULT_BTR_LOOP_FACTOR = 2           # v8.4.2 config_btr_subcycle_loop_factor default
SPLIT_IMPLICIT_DX_KM = 2.0
SPLIT_IMPLICIT_DEPTH_M = 1000.0
#: A coast or slope analysis beyond this many points is refused (about 2 GB of float64 temporaries).
MAX_WORKING_CELLS = 40_000_000


class GeographyRefusal(dens.DensityRefusal):
    """A request this module cannot honour (a bad table, an empty region, a mesh without a field)."""


# ---------------------------------------------------------------------------
# the working grid: bathymetry reduced to the resolution a builder needs
# ---------------------------------------------------------------------------


@dataclass
class WorkingGrid:
    """Bathymetry on a regular grid at about the builder's resolution: ``depth`` (m, positive down,
    NaN on land) and ``ocean`` (wet area fraction >= 0.5) per point."""

    lat: np.ndarray
    lon: np.ndarray
    depth: np.ndarray
    ocean: np.ndarray

    @property
    def dy_m(self) -> float:
        return float(np.mean(np.diff(self.lat))) * dens.KM_PER_DEG * 1000.0

    @property
    def dx_m_rows(self) -> np.ndarray:
        return (float(np.mean(np.diff(self.lon))) * dens.KM_PER_DEG * 1000.0
                * np.cos(np.radians(self.lat)))


def working_grid(bathymetry, *, target_km: float,
                 region: tuple[float, float, float, float] | None = None) -> WorkingGrid:
    """``bathymetry`` (:class:`woof.hex.mpas_ocean.global_init_v842.Bathymetry`) cut to ``region``
    ``(west, south, east, north)`` and block-averaged (cos-latitude weighted, over the wet part, as
    the init's cell means are) to blocks no wider than ``target_km``."""
    from woof.hex.mpas_ocean.global_init_v842 import _block_mean

    lat = np.asarray(bathymetry.lat, np.float64)
    lon = np.asarray(bathymetry.lon, np.float64)
    elevation = bathymetry.elevation
    if region is not None:
        west, south, east, north = region
        if not (west < east and south < north):
            raise GeographyRefusal(f"region {region} is not (west, south, east, north)")
        rows = np.flatnonzero((lat >= south) & (lat <= north))
        cols = np.flatnonzero((lon >= west) & (lon <= east))
        if rows.size < 2 or cols.size < 2:
            raise GeographyRefusal(f"region {region} holds fewer than two bathymetry points per axis")
        lat, lon = lat[rows], lon[cols]
        elevation = elevation[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    step_km = abs(float(np.median(np.diff(lat)))) * dens.KM_PER_DEG
    block = max(1, int(math.floor(target_km / max(step_km, 1e-9))))
    block = min(block, lat.size // 2, lon.size // 2) or 1
    cells = (lat.size // block) * (lon.size // block)
    if cells > MAX_WORKING_CELLS:
        raise GeographyRefusal(f"the working grid would hold {cells:,} points (> {MAX_WORKING_CELLS:,}): give a "
                               "region (W,S,E,N) or a coarser working_km")
    blat, blon, tot, wet_w, wet_sum = _block_mean(lat, lon, elevation, block)
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = np.where(wet_w > 0, -wet_sum / np.where(wet_w > 0, wet_w, 1.0), np.nan)
        frac = np.where(tot > 0, wet_w / np.where(tot > 0, tot, 1.0), 0.0)
    ocean = frac >= 0.5
    return WorkingGrid(lat=blat, lon=blon, depth=np.where(ocean, depth, np.nan), ocean=ocean)


def _origin(kind: str, bathymetry, **extra) -> dict[str, Any]:
    return {"builder": kind, "bathymetry": getattr(bathymetry, "source", "") or "array", **extra}


# ---------------------------------------------------------------------------
# density builders
# ---------------------------------------------------------------------------


def coastline_points(grid: WorkingGrid) -> tuple[np.ndarray, np.ndarray]:
    """Ocean points with a dry 4-neighbour (or at the grid edge next to a dry one): the shoreline."""
    ocean = grid.ocean
    dry = np.pad(~ocean, 1, mode="edge")
    touches = (dry[:-2, 1:-1] | dry[2:, 1:-1] | dry[1:-1, :-2] | dry[1:-1, 2:])
    rows, cols = np.nonzero(ocean & touches)
    return grid.lat[rows], grid.lon[cols]


def coast_source(bathymetry, *, fine_km: float, within_km: float | None = None,
                 region: tuple[float, float, float, float] | None = None,
                 working_km: float | None = None) -> dens.GriddedSource:
    """``fine_km`` on ocean points within ``within_km`` (default ``2 * fine_km``) of the shoreline."""
    from scipy.spatial import cKDTree

    dens._require_positive(fine_km, "coast fine_km")
    within = 2.0 * fine_km if within_km is None else float(within_km)
    dens._require_positive(within, "coast within_km")
    grid = working_grid(bathymetry, target_km=working_km or 0.5 * fine_km, region=region)
    c_lat, c_lon = coastline_points(grid)
    if c_lat.size == 0:
        raise GeographyRefusal("coast: the region has no shoreline (all ocean or all land)")
    la, lo = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    wet = grid.ocean
    dist, _ = cKDTree(dens._xyz(c_lat, c_lon)).query(
        dens._xyz(la[wet], lo[wet]), k=1, distance_upper_bound=dens._chord(within))
    spacing = np.full(grid.ocean.shape, np.nan)
    near = np.isfinite(dist)
    spacing[np.nonzero(wet)[0][near], np.nonzero(wet)[1][near]] = float(fine_km)
    return dens.GriddedSource(
        lat=grid.lat, lon=grid.lon, spacing_km=spacing, name="ocean-coast",
        origin=_origin("coast", bathymetry, within_km=within, coastline_points=int(c_lat.size)))


def topographic_length_km(grid: WorkingGrid, *, min_depth_m: float = DEFAULT_MIN_DEPTH_M) -> np.ndarray:
    """``H / |grad H|`` (km) on ocean points deeper than ``min_depth_m`` (NaN elsewhere), with
    centred differences in metres (one-sided at the edges; a dry neighbour counts as ``H = 0``)."""
    h = np.where(grid.ocean, np.nan_to_num(grid.depth, nan=0.0), 0.0)
    dhdy = np.gradient(h, grid.dy_m, axis=0)
    dhdx = np.gradient(h, axis=1) / np.maximum(grid.dx_m_rows, 1.0)[:, None]
    slope = np.hypot(dhdx, dhdy)
    with np.errstate(divide="ignore", invalid="ignore"):
        length = np.where(slope > 0, h / slope, np.inf) / 1000.0
    return np.where(grid.ocean & (h > min_depth_m), length, np.nan)


def slope_source(bathymetry, *, fine_km: float, coarse_km: float,
                 cells_per_scale: float = DEFAULT_CELLS_PER_SCALE,
                 min_depth_m: float = DEFAULT_MIN_DEPTH_M,
                 region: tuple[float, float, float, float] | None = None,
                 working_km: float | None = None) -> dens.GriddedSource:
    """Spacing ``(H / |grad H|) / cells_per_scale`` clipped to ``[fine_km, coarse_km]``; nothing
    asked where that reaches ``coarse_km``."""
    dens._check_spacings(fine_km, coarse_km)
    dens._require_positive(cells_per_scale, "cells_per_scale")
    grid = working_grid(bathymetry, target_km=working_km or 0.5 * fine_km, region=region)
    want = topographic_length_km(grid, min_depth_m=min_depth_m) / float(cells_per_scale)
    spacing = np.where(np.isfinite(want) & (want < coarse_km), np.maximum(want, fine_km), np.nan)
    return dens.GriddedSource(
        lat=grid.lat, lon=grid.lon, spacing_km=spacing, name="ocean-bathy-slope",
        origin=_origin("bathy_slope", bathymetry, coarse_km=coarse_km, cells_per_scale=cells_per_scale,
                       min_depth_m=min_depth_m))


def rrs_spacing(lat_deg, eq_km: float, pole_km: float) -> np.ndarray:
    """MPAS-Tools ``RRS_CellWidthVsLat``: ``pole / ((1 - g) sin^4|lat| + g)^(1/4)``, ``g = (pole/eq)^4``."""
    gamma = (float(pole_km) / float(eq_km)) ** 4.0
    s4 = np.power(np.sin(np.deg2rad(np.abs(np.asarray(lat_deg, np.float64)))), 4.0)
    return float(pole_km) / np.power((1.0 - gamma) * s4 + gamma, 0.25)


def rossby_radius_km(lat_deg, depth_m, *, n_bv: float = DEFAULT_BRUNT_VAISALA) -> np.ndarray:
    """Hallberg (2013): ``Ld = c / sqrt(f^2 + 2 beta c)``, ``c = N H / pi`` (km)."""
    phi = np.deg2rad(np.asarray(lat_deg, np.float64))
    c = float(n_bv) * np.asarray(depth_m, np.float64) / math.pi
    f = 2.0 * OMEGA * np.sin(phi)
    beta = 2.0 * OMEGA * np.cos(phi) / (EARTH_RADIUS_KM * 1000.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / np.sqrt(f * f + 2.0 * beta * c) / 1000.0


def rossby_source(*, fine_km: float, coarse_km: float, method: str = "rrs",
                  eq_km: float | None = None, pole_km: float | None = None, bathymetry=None,
                  cells_per_radius: float = DEFAULT_CELLS_PER_RADIUS,
                  n_bv: float = DEFAULT_BRUNT_VAISALA,
                  region: tuple[float, float, float, float] | None = None,
                  working_km: float | None = None) -> dens.GriddedSource:
    """Rossby-radius spacing clipped to ``[fine_km, coarse_km]`` (see the module docstring).

    ``rrs``: latitude only, ``eq_km`` (default ``coarse_km``) at the equator to ``pole_km`` (default
    ``fine_km``) at the poles, over ``region`` (default the raster's whole latitude band).
    ``physical``: from ``bathymetry``'s depth."""
    dens._check_spacings(fine_km, coarse_km)
    if method == "rrs":
        west, south, east, north = region or (-180.0, -dens.MAX_ABS_LAT, 180.0, dens.MAX_ABS_LAT)
        step = max(0.05, min(1.0, 0.25 * fine_km / dens.KM_PER_DEG))
        lat = np.arange(south, north + 0.5 * step, step)
        lon = np.arange(west, east + 0.5, 1.0)          # zonal: the columns only need to cover the region
        width = rrs_spacing(lat, eq_km or coarse_km, pole_km or fine_km)
        spacing = np.broadcast_to(np.clip(width, fine_km, coarse_km)[:, None], (lat.size, lon.size)).copy()
        origin = {"builder": "rossby_radius", "method": "rrs", "eq_km": eq_km or coarse_km,
                  "pole_km": pole_km or fine_km}
    elif method == "physical":
        if bathymetry is None:
            raise GeographyRefusal("rossby method 'physical' needs bathymetry (its depth sets c = N H / pi)")
        dens._require_positive(cells_per_radius, "cells_per_radius")
        grid = working_grid(bathymetry, target_km=working_km or 0.5 * fine_km, region=region)
        lat, lon = grid.lat, grid.lon
        rd = rossby_radius_km(lat[:, None], grid.depth, n_bv=n_bv) / float(cells_per_radius)
        spacing = np.where(np.isfinite(rd), np.clip(rd, fine_km, coarse_km), np.nan)
        origin = _origin("rossby_radius", bathymetry, method="physical", n_bv=n_bv,
                         cells_per_radius=cells_per_radius)
    else:
        raise GeographyRefusal(f"rossby method {method!r}: expected 'rrs' or 'physical'")
    spacing = np.where(spacing < coarse_km, spacing, np.nan)
    return dens.GriddedSource(lat=lat, lon=lon, spacing_km=spacing, name="ocean-rossby-radius",
                              origin={**origin, "coarse_km": coarse_km})


@dataclass(frozen=True)
class Strait:
    """One row of the strait table: its axis (``(lat, lon)`` points along the channel), its narrowest
    width, its sill depth (m, optional) and whether it is a declared critical passage."""

    name: str
    axis: tuple[tuple[float, float], ...]
    width_km: float
    sill_depth_m: float | None = None
    critical: bool = False
    note: str = ""

    def spacing_km(self, n_across: int = DEFAULT_N_ACROSS) -> float:
        n = int(n_across)
        if n < 1 or (n < DEFAULT_N_ACROSS and not self.critical):
            raise GeographyRefusal(
                f"strait {self.name!r}: n_across={n_across}; below {DEFAULT_N_ACROSS} cells across only a "
                "declared critical passage may go (and never below 1)")
        return float(self.width_km) / n


def load_straits(path: str | Path | None = None) -> list[Strait]:
    """The strait table (``woof-hex.ocean-straits.v1``): the shipped one, or ``path``."""
    path = STRAITS_PATH if path is None else Path(path)
    data = json.loads(Path(path).read_text())
    if data.get("schema") != STRAITS_SCHEMA:
        raise GeographyRefusal(f"{path}: schema {data.get('schema')!r}, expected {STRAITS_SCHEMA!r}")
    out: list[Strait] = []
    seen: set[str] = set()
    for row in data.get("straits", []):
        name = str(row["name"])
        if name in seen:
            raise GeographyRefusal(f"{path}: strait {name!r} twice")
        seen.add(name)
        axis = tuple((float(p[0]), float(p[1])) for p in row["axis"])
        if len(axis) < 2 or any(not (-90 <= a <= 90 and -180 <= o <= 180) for a, o in axis):
            raise GeographyRefusal(f"{path}: strait {name!r} needs >= 2 axis points (lat, lon) in range")
        width = float(row["width_km"])
        dens._require_positive(width, f"strait {name!r} width_km")
        sill = row.get("sill_depth_m")
        out.append(Strait(name=name, axis=axis, width_km=width,
                          sill_depth_m=None if sill is None else float(sill),
                          critical=bool(row.get("critical", False)), note=str(row.get("note", ""))))
    if not out:
        raise GeographyRefusal(f"{path}: the strait table is empty")
    return out


def strait_sources(straits: Sequence[Strait], *, n_across: int = DEFAULT_N_ACROSS,
                   critical_n_across: int | None = None, floor_km: float | None = None,
                   names: Sequence[str] | None = None) -> list[dens.CorridorSource]:
    """One corridor per strait: ``width / n`` (``critical_n_across`` for a critical one, default
    ``n_across``) within ``width_km`` of its axis, never finer than ``floor_km``."""
    chosen = list(straits)
    if names is not None:
        known = {s.name: s for s in straits}
        missing = sorted(set(names) - set(known))
        if missing:
            raise GeographyRefusal(f"no strait named {missing} in the table")
        chosen = [known[n] for n in names]
    sources = []
    for s in chosen:
        n = critical_n_across if (s.critical and critical_n_across is not None) else n_across
        fine = s.spacing_km(n)
        if floor_km is not None:
            fine = max(fine, float(floor_km))
        lat = np.array([p[0] for p in s.axis])
        lon = np.array([p[1] for p in s.axis])
        sources.append(dens.CorridorSource(
            polylines=[(lat, lon)], points=[], areas=[], fine_km=fine, half_width_km=float(s.width_km),
            name=f"strait:{s.name}",
            origin={"strait": s.name, "width_km": s.width_km, "n_across": n, "critical": s.critical}))
    return sources


def ocean_density(sources: Sequence[dens.DensitySource], *, background_km: float,
                  **build_options) -> dens.DensityRaster:
    """Paint, limit and verify through ``density.py``'s one pipeline."""
    return dens.build_density(list(sources), background_km=background_km, **build_options)


# ---------------------------------------------------------------------------
# mesh quality
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityLimits:
    min_triangle_quality: float = 0.6
    max_orthogonality: float = 0.05
    max_neighbour_ratio: float = 1.15


def _index0(mesh: Mapping, name: str, one_based: bool) -> np.ndarray:
    a = np.asarray(mesh[name], np.int64)
    return a - 1 if one_based else a


def _cart(mesh: Mapping, kind: str) -> np.ndarray:
    lat = np.asarray(mesh[f"lat{kind}"], np.float64)
    lon = np.asarray(mesh[f"lon{kind}"], np.float64)
    c = np.cos(lat)
    return np.stack((c * np.cos(lon), c * np.sin(lon), np.sin(lat)), axis=-1)


def triangle_quality(mesh: Mapping, *, one_based: bool = True) -> np.ndarray:
    """Per vertex, the Delaunay triangle of its three cell centres: ``4 sqrt(3) A / (a^2 + b^2 + c^2)``
    (1 for equilateral, 0 for degenerate; chords on the unit sphere). NaN where a cell is missing."""
    cov = _index0(mesh, "cellsOnVertex", one_based)
    xyz = _cart(mesh, "Cell")
    cov = np.where(cov < xyz.shape[0], cov, -1)
    ok = np.all(cov >= 0, axis=1)
    p = xyz[np.where(cov >= 0, cov, 0)]
    a = p[:, 1] - p[:, 0]
    b = p[:, 2] - p[:, 1]
    c = p[:, 0] - p[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(a, -c), axis=1)
    s2 = (a * a).sum(1) + (b * b).sum(1) + (c * c).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = 4.0 * math.sqrt(3.0) * area / s2
    return np.where(ok, q, np.nan)


def edge_orthogonality(mesh: Mapping, *, one_based: bool = True) -> np.ndarray:
    """Per interior edge ``|cos|`` of the angle between its cell-centre chord and its vertex chord."""
    c = _cart(mesh, "Cell")
    v = _cart(mesh, "Vertex")
    coe = _index0(mesh, "cellsOnEdge", one_based)
    voe = _index0(mesh, "verticesOnEdge", one_based)
    coe = np.where(coe < c.shape[0], coe, -1)
    voe = np.where(voe < v.shape[0], voe, -1)
    ok = np.all(coe >= 0, axis=1) & np.all(voe >= 0, axis=1)
    dc = c[np.maximum(coe[:, 1], 0)] - c[np.maximum(coe[:, 0], 0)]
    dv = v[np.maximum(voe[:, 1], 0)] - v[np.maximum(voe[:, 0], 0)]
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.abs((dc * dv).sum(1)) / (np.linalg.norm(dc, axis=1) * np.linalg.norm(dv, axis=1))
    return np.where(ok, cos, np.nan)


def neighbour_ratio(mesh: Mapping, *, keep: np.ndarray | None = None, one_based: bool = True) -> np.ndarray:
    """Per edge between two (kept) cells, ``max(s1/s2, s2/s1)`` with ``s = sqrt(areaCell)``."""
    n = np.asarray(mesh["areaCell"]).shape[0]
    coe = _index0(mesh, "cellsOnEdge", one_based)
    coe = np.where(coe < n, coe, -1)
    ok = np.all(coe >= 0, axis=1)
    if keep is not None:
        keep = np.asarray(keep, bool)
        ok &= keep[np.maximum(coe[:, 0], 0)] & keep[np.maximum(coe[:, 1], 0)]
    s = np.sqrt(np.asarray(mesh["areaCell"], np.float64))
    s1 = s[np.maximum(coe[:, 0], 0)]
    s2 = s[np.maximum(coe[:, 1], 0)]
    return np.where(ok, np.maximum(s1 / s2, s2 / s1), np.nan)


def ocean_neighbour_count(mesh: Mapping, keep: np.ndarray, *, one_based: bool = True) -> np.ndarray:
    """Kept neighbours of each cell (``cellsOnCell`` over ``nEdgesOnCell``)."""
    coc = _index0(mesh, "cellsOnCell", one_based)
    ne = np.asarray(mesh["nEdgesOnCell"], np.int64)
    keep = np.asarray(keep, bool)
    valid = (np.arange(coc.shape[1])[None, :] < ne[:, None]) & (coc >= 0) & (coc < keep.size)
    return (valid & keep[np.where(valid, coc, 0)]).sum(axis=1)


@dataclass
class QualityReport:
    values: dict[str, Any]
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def check(self) -> None:
        if self.failures:
            raise GeographyRefusal("ocean mesh quality: " + "; ".join(self.failures))

    def as_dict(self) -> dict[str, Any]:
        return {"schema": QUALITY_SCHEMA, "ok": self.ok, "failures": list(self.failures), **self.values}


def _worst(values: np.ndarray, *, high: bool) -> tuple[float, int]:
    finite = np.isfinite(values)
    if not finite.any():
        return float("nan"), -1
    idx = np.flatnonzero(finite)
    k = idx[np.argmax(values[idx])] if high else idx[np.argmin(values[idx])]
    return float(values[k]), int(k)


def mesh_quality(mesh: Mapping, *, keep: np.ndarray | None = None,
                 passage_cells: np.ndarray | None = None, limits: QualityLimits = QualityLimits(),
                 one_based: bool = True) -> QualityReport:
    """The ocean gates over ``mesh`` (MPAS mesh arrays; ``keep`` the ocean cells, default all)."""
    n_cells = int(np.asarray(mesh["areaCell"]).shape[0])
    keep = np.ones(n_cells, bool) if keep is None else np.asarray(keep, bool)
    tq = triangle_quality(mesh, one_based=one_based)
    cov = _index0(mesh, "cellsOnVertex", one_based)
    cov = np.where(cov < n_cells, cov, -1)
    tq = np.where(np.all(cov >= 0, axis=1) & np.all(keep[np.maximum(cov, 0)], axis=1), tq, np.nan)
    orth = edge_orthogonality(mesh, one_based=one_based)
    coe = _index0(mesh, "cellsOnEdge", one_based)
    coe = np.where(coe < n_cells, coe, -1)
    orth = np.where(np.all(coe >= 0, axis=1) & np.all(keep[np.maximum(coe, 0)], axis=1), orth, np.nan)
    ratio = neighbour_ratio(mesh, keep=keep, one_based=one_based)
    count = ocean_neighbour_count(mesh, keep, one_based=one_based)
    passages = np.zeros(n_cells, bool)
    if passage_cells is not None:
        passages[np.asarray(passage_cells, np.int64)] = True
    lonely = np.flatnonzero(keep & (count <= 1) & ~passages)
    q, qk = _worst(tq, high=False)
    o, ok_ = _worst(orth, high=True)
    r, rk = _worst(ratio, high=True)
    values = {
        "cells": n_cells, "ocean_cells": int(keep.sum()),
        "min_triangle_quality": q, "min_triangle_quality_vertex": qk,
        "max_orthogonality": o, "max_orthogonality_edge": ok_,
        "max_neighbour_ratio": r, "max_neighbour_ratio_edge": rk,
        "single_neighbour_cells": lonely[:20].tolist(), "single_neighbour_count": int(lonely.size),
        "limits": {"min_triangle_quality": limits.min_triangle_quality,
                   "max_orthogonality": limits.max_orthogonality,
                   "max_neighbour_ratio": limits.max_neighbour_ratio},
    }
    report = QualityReport(values)
    if not q >= limits.min_triangle_quality:
        report.failures.append(f"min triangle quality {q:.4f} < {limits.min_triangle_quality} (vertex {qk})")
    if not o < limits.max_orthogonality:
        report.failures.append(f"edge orthogonality {o:.4f} >= {limits.max_orthogonality} (edge {ok_})")
    if not r <= limits.max_neighbour_ratio:
        report.failures.append(f"neighbour spacing ratio {r:.4f} > {limits.max_neighbour_ratio} (edge {rk})")
    if lonely.size:
        report.failures.append(f"{lonely.size} ocean cell(s) with at most one ocean neighbour, first "
                               f"{lonely[:5].tolist()} (declare a critical passage to allow one)")
    return report


# ---------------------------------------------------------------------------
# the CFL report
# ---------------------------------------------------------------------------


def cfl_report(mesh: Mapping, bottom_depth, *, keep: np.ndarray | None = None, sphere_radius: float = 1.0,
               u_max: float = DEFAULT_U_MAX, c_internal: float = DEFAULT_C_INTERNAL,
               safety: float = DEFAULT_SAFETY, seconds_per_km: float = DEFAULT_SECONDS_PER_KM,
               btr_loop_factor: int = DEFAULT_BTR_LOOP_FACTOR, one_based: bool = True) -> dict[str, Any]:
    """The limits per edge, their binding cells and suggested steps (seconds).

    ``dcEdge`` is scaled by ``sphere_radius`` (1 when the file already holds metres). ``bottom_depth``
    (m) per cell; an edge's barotropic speed uses the deeper of its (kept) cells."""
    coe = _index0(mesh, "cellsOnEdge", one_based)
    dc = np.asarray(mesh["dcEdge"], np.float64) * float(sphere_radius)
    h = np.asarray(bottom_depth, np.float64)
    n_cells = h.shape[0]
    keep = np.ones(n_cells, bool) if keep is None else np.asarray(keep, bool)
    have = (coe >= 0) & (coe < n_cells)
    have &= keep[np.where(have, coe, 0)]
    used = have.any(axis=1)
    if not used.any():
        raise GeographyRefusal("cfl: no edge touches an ocean cell")
    depth = np.where(have, h[np.where(have, coe, 0)], -np.inf).max(axis=1)
    depth = np.maximum(depth, 0.0)
    with np.errstate(divide="ignore"):
        btr = np.where(used & (depth > 0), dc / np.sqrt(GRAVITY * depth), np.inf)
    adv = np.where(used, dc / float(u_max), np.inf)
    internal = np.where(used & (depth > 0), dc / float(c_internal), np.inf)

    def binding(limit):
        if not np.isfinite(limit).any():
            return {"limit_s": float("inf"), "edge": -1, "cell": -1, "lat": float("nan"),
                    "lon": float("nan"), "dcEdge_km": float("nan"), "depth_m": 0.0}
        e = int(np.argmin(limit))
        c = int(coe[e, 0] if have[e, 0] else coe[e, 1])
        lat = float(np.degrees(np.asarray(mesh["latCell"], np.float64)[c]))
        lon = float(np.degrees(np.asarray(mesh["lonCell"], np.float64)[c]))
        return {"limit_s": float(limit[e]), "edge": e, "cell": c, "lat": lat, "lon": lon,
                "dcEdge_km": float(dc[e] / 1000.0), "depth_m": float(depth[e])}

    dx_min_km = float(dc[used].min() / 1000.0)
    rule = seconds_per_km * dx_min_km
    b_adv, b_int, b_btr = binding(adv), binding(internal), binding(btr)
    dt = min(rule, safety * b_adv["limit_s"], safety * b_int["limit_s"])
    btr_dt = safety * b_btr["limit_s"]
    n_btr = int(math.ceil(dt / btr_dt)) if math.isfinite(btr_dt) and btr_dt > 0 else 0
    small = used & (dc / 1000.0 <= SPLIT_IMPLICIT_DX_KM) & (depth >= SPLIT_IMPLICIT_DEPTH_M)
    return {
        "schema": CFL_SCHEMA,
        "edges": int(used.sum()), "dx_min_km": dx_min_km, "depth_max_m": float(depth[used].max()),
        "assumed": {"u_max_m_s": u_max, "c_internal_m_s": c_internal, "safety": safety,
                    "seconds_per_km": seconds_per_km, "btr_subcycle_loop_factor": btr_loop_factor},
        "barotropic": b_btr, "internal_wave": b_int, "advective": b_adv,
        "e3sm_rule_dt_s": rule,
        "suggest": {"config_dt_s": dt, "config_btr_dt_s": btr_dt, "btr_subcycles": n_btr,
                    "btr_subcycles_with_loop_factor": n_btr * int(btr_loop_factor)},
        "split_implicit_recommended": bool(small.any()),
        "split_implicit_edges": int(small.sum()),
        "split_implicit_note": ("cells <= 2 km over water >= 1000 m deep: the barotropic CFL binds; "
                                "split-implicit (the E3SM lane's split_implicit, plan E4b) removes it"
                                if small.any() else ""),
    }


CFL_MESH_FIELDS = ("cellsOnEdge", "dcEdge", "latCell", "lonCell", "bottomDepth", "maxLevelCell")


def cfl_from_file(path, *, depth_m: float | None = None, **options) -> dict[str, Any]:
    """:func:`cfl_report` on an MPAS mesh or init file (``bottomDepth`` from the file, or a constant)."""
    from woof.hex.mpas_ocean import stream_io_v842

    v, attributes, _ = stream_io_v842.read_mesh_file(path, CFL_MESH_FIELDS)
    missing = [n for n in CFL_MESH_FIELDS[:4] if n not in v]
    if missing:
        raise GeographyRefusal(f"{path}: not an MPAS mesh (no {missing})")
    if depth_m is not None:
        depth = np.full(v["latCell"].shape[0], float(depth_m))
    elif "bottomDepth" in v:
        depth = np.asarray(v["bottomDepth"], np.float64).reshape(-1)
    else:
        raise GeographyRefusal(f"{path}: no bottomDepth; pass --depth-m to assume one")
    radius = options.pop("sphere_radius", None)
    if radius is None:
        sphere = str(attributes.get("on_a_sphere", "")).strip().strip("\x00").upper() == "YES"
        stored = float(attributes.get("sphere_radius", 0.0) or 0.0)
        # a unit-sphere grid (x1.*.grid.nc) holds dcEdge in radians: scale to the MPAS sphere
        radius = MPAS_SPHERE_RADIUS_M if sphere and 0.0 < stored < 2.0 else 1.0
        if radius == 1.0 and float(np.max(v["dcEdge"])) < 10.0:
            raise GeographyRefusal(f"{path}: dcEdge is at most {float(np.max(v['dcEdge']))} but the file gives no "
                                   "unit-sphere radius; pass sphere_radius")
    options["sphere_radius"] = radius
    keep = None
    if "maxLevelCell" in v:
        keep = np.asarray(v["maxLevelCell"]).reshape(-1) > 0
    report = cfl_report(v, depth, keep=keep, **options)
    report["file"] = str(path)
    report["on_a_sphere"] = str(attributes.get("on_a_sphere", "")).strip().strip("\x00")
    return report


# ---------------------------------------------------------------------------
# culling and connectivity (plan S1b)
# ---------------------------------------------------------------------------

#: The shipped critical passages and land blockages (MPAS-Dev geometric_features, BSD; a modified
#: derivative, see ``data/critical_transects.NOTICE.txt``).
TRANSECTS_PATH = Path(__file__).resolve().parent / "data" / "critical_transects.v1.json"
TRANSECTS_SCHEMA = "woof-hex.ocean-critical-transects.v1"
#: compass widens critical passages poleward of this latitude (``widen_transect_edge_masks``), where
#: a one-cell channel freezes shut.
DEFAULT_WIDEN_POLEWARD_DEG = 43.0
DEFAULT_RX0_MAX = 0.2


@dataclass(frozen=True)
class Transect:
    """A transect forced open (``passage``) or closed (``blockage``): ``(lat, lon)`` points in
    degrees; a passage's ``depth_m`` is the minimum depth it is deepened to."""

    name: str
    kind: str
    points: tuple[tuple[float, float], ...]
    depth_m: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("passage", "blockage"):
            raise GeographyRefusal(f"transect {self.name!r}: kind {self.kind!r} is not passage or blockage")
        if len(self.points) < 2:
            raise GeographyRefusal(f"transect {self.name!r} needs at least two points")


def load_transects(path: str | Path | None = None) -> list[Transect]:
    """The critical transects (``woof-hex.ocean-critical-transects.v1``, GeoJSON LineStrings)."""
    path = TRANSECTS_PATH if path is None else Path(path)
    data = json.loads(Path(path).read_text())
    if data.get("schema") != TRANSECTS_SCHEMA:
        raise GeographyRefusal(f"{path}: schema {data.get('schema')!r}, expected {TRANSECTS_SCHEMA!r}")
    out = []
    for feature in data.get("features", []):
        p = feature["properties"]
        g = feature["geometry"]
        if g["type"] != "LineString":
            raise GeographyRefusal(f"{path}: {p.get('name')!r} is a {g['type']}, not a LineString")
        depth = p.get("depth_m")
        out.append(Transect(name=str(p["name"]), kind=str(p["kind"]),
                            points=tuple((float(y), float(x)) for x, y in g["coordinates"]),
                            depth_m=None if depth is None else float(depth)))
    return out


def strait_transects(straits: Sequence[Strait]) -> list[Transect]:
    """The straits that are critical or carry a sill depth, as passages along their axes (the sill
    depth their minimum)."""
    return [Transect(name=f"strait:{s.name}", kind="passage", points=s.axis, depth_m=s.sill_depth_m)
            for s in straits if s.critical or s.sill_depth_m is not None]


def _densify(points: Sequence[tuple[float, float]], step_km: float) -> np.ndarray:
    """Points every ``<= step_km`` along each great-circle segment (unit vectors)."""
    xyz = dens._xyz(np.array([p[0] for p in points]), np.array([p[1] for p in points]))
    out = [xyz[:1]]
    for a, b in zip(xyz[:-1], xyz[1:]):
        angle = float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))
        n = max(1, int(math.ceil(angle * EARTH_RADIUS_KM / step_km)))
        if angle == 0.0:
            continue
        t = np.arange(1, n + 1)[:, None] / n
        seg = (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / math.sin(angle)
        out.append(seg)
    pts = np.concatenate(out)
    return pts / np.linalg.norm(pts, axis=1)[:, None]


def _cell_tree(mesh: Mapping):
    from scipy.spatial import cKDTree
    return cKDTree(_cart(mesh, "Cell"))


def _step_km(mesh: Mapping, one_based: bool = True, sphere_radius_km: float = EARTH_RADIUS_KM) -> float:
    """A tenth of the closest pair of neighbouring cell centres (from their positions, so the mesh's
    length and area units do not matter)."""
    xyz = _cart(mesh, "Cell")
    coc = _index0(mesh, "cellsOnCell", one_based)
    ok = (coc >= 0) & (coc < xyz.shape[0])
    d = np.linalg.norm(xyz[:, None, :] - xyz[np.where(ok, coc, 0)], axis=-1)
    chord = float(np.min(np.where(ok & (d > 0), d, np.inf)))
    return 0.1 * 2.0 * math.asin(min(chord / 2.0, 1.0)) * sphere_radius_km


def transect_cells(mesh: Mapping, transect: Transect, *, step_km: float | None = None,
                   sphere_radius_km: float = EARTH_RADIUS_KM, tree=None, one_based: bool = True) -> np.ndarray:
    """The cells (0-based, sorted) a transect crosses: dense samples, each in its nearest generator's
    cell (an MPAS cell is its generator's Voronoi region), every tenth of the closest pair of cell
    centres."""
    tree = tree or _cell_tree(mesh)
    pts = _densify(transect.points, step_km or _step_km(mesh, one_based, sphere_radius_km))
    _, idx = tree.query(pts, k=1)
    return np.unique(idx)


@dataclass
class OceanCull:
    """What :func:`ocean_cull_mask` decided: ``keep`` (the ocean cells), the passage and blockage
    cells, each passage's minimum depth per cell, and the connected components kept and dropped."""

    keep: np.ndarray
    passage_cells: np.ndarray
    blockage_cells: np.ndarray
    passage_min_depth: np.ndarray            # per cell, m; 0 where no passage asks
    kept_components: list[dict[str, Any]]
    dropped_components: int
    dropped_cells: int
    transects: list[dict[str, Any]]

    @property
    def mask_sha256(self) -> str:
        """The cull mask's identity for the mesh manifest (moves and coupling verify it)."""
        import hashlib
        h = hashlib.sha256(b"woof-hex.ocean-cull.v1\0")
        h.update(np.asarray(self.keep, np.uint8).tobytes())
        h.update(np.asarray(self.passage_cells, "<i8").tobytes())
        return h.hexdigest()

    def manifest(self) -> dict[str, Any]:
        return {"schema": "woof-hex.ocean-cull.v1", "mask_sha256": self.mask_sha256,
                "ocean_cells": int(self.keep.sum()), "cells": int(self.keep.size),
                "passage_cells": int(self.passage_cells.size), "blockage_cells": int(self.blockage_cells.size),
                "kept_components": self.kept_components, "dropped_components": self.dropped_components,
                "dropped_cells": self.dropped_cells, "transects": self.transects}


def _neighbours(mesh: Mapping, one_based: bool) -> tuple[np.ndarray, np.ndarray]:
    coc = _index0(mesh, "cellsOnCell", one_based)
    ne = np.asarray(mesh["nEdgesOnCell"], np.int64)
    n = coc.shape[0]
    valid = (np.arange(coc.shape[1])[None, :] < ne[:, None]) & (coc >= 0) & (coc < n)
    return coc, valid


def wet_components(mesh: Mapping, wet: np.ndarray, *, one_based: bool = True) -> np.ndarray:
    """Connected-component label per cell over ``cellsOnCell`` among ``wet`` cells (-1: dry); labels
    are numbered by their lowest cell index, so they are deterministic."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    wet = np.asarray(wet, bool)
    coc, valid = _neighbours(mesh, one_based)
    n = wet.size
    rows = np.broadcast_to(np.arange(n)[:, None], coc.shape)
    link = valid & wet[:, None] & wet[np.where(valid, coc, 0)]
    graph = coo_matrix((np.ones(int(link.sum()), np.int8), (rows[link], coc[link])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    out = np.full(n, -1, np.int64)
    if wet.any():
        # renumber by each component's lowest cell
        uniq, first = np.unique(labels[wet], return_index=True)
        order = np.argsort(first, kind="stable")
        lut = np.full(int(labels.max()) + 1, -1, np.int64)
        lut[uniq[order]] = np.arange(uniq.size)
        out[wet] = lut[labels[wet]]
    return out


def ocean_cull_mask(mesh: Mapping, bottom_depth_observed, *, minimum_depth: float = 15.0,
                    transects: Sequence[Transect] | None = (), basins: Sequence[tuple[str, float, float]] = (),
                    seed: tuple[float, float] | None = None,
                    widen_poleward_deg: float | None = DEFAULT_WIDEN_POLEWARD_DEG,
                    sphere_radius_km: float = EARTH_RADIUS_KM, one_based: bool = True) -> OceanCull:
    """The ocean cells to keep.

    1. Wet: ``bottom_depth_observed > minimum_depth`` (m; NaN is land).
    2. Blockage cells are made land, then passage cells are made ocean (an open passage wins where
       both cross a cell), widened by one ring of neighbours poleward of ``widen_poleward_deg``
       (compass's ``widen_transect_edge_masks``; None: never). A passage's own cells take its
       ``depth_m`` as their minimum depth, the ring ``minimum_depth`` only.
    3. A flood fill over ``cellsOnCell`` keeps the component holding ``seed`` (``(lat, lon)``,
       default: the largest component, ties to the lowest cell) and every component holding a
       declared basin ``(name, lat, lon)`` (as the Caspian is); a declared basin on land is refused.
    ``transects=None`` uses the shipped critical transects."""
    depth = np.asarray(bottom_depth_observed, np.float64).reshape(-1)
    n = depth.size
    wet = np.isfinite(depth) & (depth > float(minimum_depth))
    transects = load_transects() if transects is None else list(transects)
    tree = _cell_tree(mesh)
    coc, valid = _neighbours(mesh, one_based)
    lat_cell = np.degrees(np.asarray(mesh["latCell"], np.float64))
    passage = np.zeros(n, bool)
    blockage = np.zeros(n, bool)
    min_depth = np.zeros(n)
    record = []
    step = _step_km(mesh, one_based, sphere_radius_km)
    for t in transects:
        cells = transect_cells(mesh, t, step_km=step, tree=tree)
        if t.kind == "blockage":
            blockage[cells] = True
            record.append({"name": t.name, "kind": t.kind, "cells": int(cells.size)})
            continue
        ring = np.zeros(0, np.int64)
        if widen_poleward_deg is not None:
            polar = cells[np.abs(lat_cell[cells]) > widen_poleward_deg]
            if polar.size:
                ring = np.setdiff1d(coc[polar][valid[polar]], cells)
        # the transect's own cells take its depth; the widening ring is opened at the minimum depth only
        passage[cells] = True
        passage[ring] = True
        floor = max(float(minimum_depth), t.depth_m or 0.0)
        min_depth[cells] = np.maximum(min_depth[cells], floor)
        min_depth[ring] = np.maximum(min_depth[ring], float(minimum_depth))
        record.append({"name": t.name, "kind": t.kind, "cells": int(cells.size), "ring_cells": int(ring.size)})
    wet &= ~blockage
    wet |= passage
    labels = wet_components(mesh, wet, one_based=one_based)
    n_comp = int(labels.max()) + 1 if wet.any() else 0
    if n_comp == 0:
        raise GeographyRefusal("ocean cull: no wet cell")
    sizes = np.bincount(labels[wet], minlength=n_comp)
    if seed is None:
        main = int(np.argmax(sizes))
        main_name = "largest"
    else:
        _, c = tree.query(dens._xyz(np.array([seed[0]]), np.array([seed[1]]))[0])
        if labels[c] < 0:
            raise GeographyRefusal(f"ocean cull: the seed {seed} lands in a dry cell ({int(c)})")
        main, main_name = int(labels[c]), "seed"
    kept = {main: main_name}
    for name, la, lo in basins:
        _, c = tree.query(dens._xyz(np.array([la]), np.array([lo]))[0])
        if labels[c] < 0:
            raise GeographyRefusal(f"ocean cull: declared basin {name!r} at ({la}, {lo}) lands in a dry cell")
        kept.setdefault(int(labels[c]), str(name))
    keep = np.isin(labels, list(kept))
    comps = [{"name": nm, "cells": int(sizes[lab])} for lab, nm in sorted(kept.items())]
    passage_cells = np.flatnonzero(passage & keep)
    return OceanCull(keep=keep, passage_cells=passage_cells, blockage_cells=np.flatnonzero(blockage),
                     passage_min_depth=np.where(passage & keep, min_depth, 0.0), kept_components=comps,
                     dropped_components=n_comp - len(kept), dropped_cells=int((wet & ~keep).sum()),
                     transects=record)


def passage_depths(mesh: Mapping, cull: OceanCull, bottom_depth_observed, bathymetry,
                   transects: Sequence[Transect], *, sphere_radius_km: float = EARTH_RADIUS_KM,
                   one_based: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """Depths with every passage cell at its sill (thalweg) depth, not its cell mean.

    Each passage is sampled on the raw ``bathymetry`` (nearest point) at the bathymetry's own spacing;
    a passage cell's depth is the deepest of: its cell mean, the deepest sample of any passage inside
    it (where the thalweg crosses the transect), and the passage's declared minimum. Returns the new
    depths and a report (cells changed, the largest deepening)."""
    out = np.array(bottom_depth_observed, np.float64).reshape(-1).copy()
    before = out.copy()
    tree = _cell_tree(mesh)
    lat = np.asarray(bathymetry.lat, np.float64)
    lon = np.asarray(bathymetry.lon, np.float64)
    step = 0.5 * abs(float(np.median(np.diff(lat)))) * dens.KM_PER_DEG
    for t in transects:
        if t.kind != "passage":
            continue
        pts = _densify(t.points, step)
        _, cells = tree.query(pts, k=1)
        p_lat = np.degrees(np.arcsin(np.clip(pts[:, 2], -1, 1)))
        p_lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        p_lon = lon[0] + np.mod(p_lon - lon[0], 360.0)          # into the axis' own convention
        elev = np.asarray(bathymetry.elevation)[dens._nearest_index(lat, p_lat), dens._nearest_index(lon, p_lon)]
        sample = np.where(elev < 0, -np.asarray(elev, np.float64), 0.0)
        mine = np.isin(cells, cull.passage_cells)
        deepest = np.zeros(out.size)
        np.maximum.at(deepest, cells[mine], sample[mine])
        hit = np.unique(cells[mine])
        cur = np.where(np.isfinite(out[hit]), out[hit], 0.0)
        out[hit] = np.maximum(cur, deepest[hit])
    floor = cull.passage_min_depth > 0
    cur = np.where(np.isfinite(out[floor]), out[floor], 0.0)
    out[floor] = np.maximum(cur, cull.passage_min_depth[floor])
    changed = np.flatnonzero(~(np.isfinite(before) & (out == before)) & cull.keep)
    deepen = np.where(np.isfinite(before[changed]), out[changed] - before[changed], out[changed])
    return out, {"cells_changed": int(changed.size),
                 "max_deepening_m": float(deepen.max()) if changed.size else 0.0}


def rx0(depth_a, depth_b) -> np.ndarray:
    """The Beckmann-Haidvogel stiffness ``|H1 - H2| / (H1 + H2)``."""
    a = np.asarray(depth_a, np.float64)
    b = np.asarray(depth_b, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(a - b) / (a + b)


def smooth_rx0(bottom_depth, mesh: Mapping, keep: np.ndarray, *, rx0_max: float = DEFAULT_RX0_MAX,
               protect: np.ndarray | None = None, max_iterations: int = 10_000,
               one_based: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """Bathymetry with ``rx0 <= rx0_max`` on every edge between two kept cells.

    An edge between two ``protect``-ed cells is exempt (a passage keeps its thalweg profile).
    Jacobi sweeps (deterministic, order-free) on two monotone quantities: each cell's depth only
    falls (except to meet its floor) and its floor only rises.  ``protect``-ed cells (a passage's thalweg) are floored at their
    own depth.  On a steep edge the deep cell is raised to ``max(H_shallow (1 + r) / (1 - r), floor)``,
    so sills (the shallow side) keep their depth; where the floor binds, the shallow cell's floor
    becomes ``floor_deep (1 - r) / (1 + r)`` and it is deepened to it.  Each cell takes the most
    restrictive of its edges per sweep.  A floor never deepens a protected cell: an edge where it would
    (two thalwegs too close to satisfy rx0 between them) is set aside, counted in ``conflict_edges``
    with its steepness in ``rx0_conflict_max``, and left out of ``rx0_after``.  The report gives the
    sweeps, the cells modified, the largest rx0 before and after and the volume change (m^3, with ``areaCell`` as given)."""
    if not (0.0 < rx0_max < 1.0):
        raise GeographyRefusal(f"rx0_max {rx0_max} must be in (0, 1)")
    keep = np.asarray(keep, bool)
    protect = np.zeros(keep.size, bool) if protect is None else np.asarray(protect, bool)
    h = np.array(bottom_depth, np.float64).reshape(-1).copy()
    h0 = h.copy()
    coe = _index0(mesh, "cellsOnEdge", one_based)
    ok = np.all((coe >= 0) & (coe < keep.size), axis=1)
    coe = coe[ok]
    both = keep[coe[:, 0]] & keep[coe[:, 1]]
    both &= ~(protect[coe[:, 0]] & protect[coe[:, 1]])
    c1, c2 = coe[both, 0], coe[both, 1]
    if np.any(~np.isfinite(h[keep]) | (h[keep] <= 0)):
        raise GeographyRefusal("smooth_rx0: every kept cell needs a positive finite depth")
    r = float(rx0_max)
    up, down = (1 + r) / (1 - r), (1 - r) / (1 + r)
    floor = np.where(protect & keep, h, 0.0)
    before = float(np.nanmax(rx0(h[c1], h[c2]))) if c1.size else 0.0
    sweeps = 0
    conflict = np.zeros(c1.size, bool)
    while sweeps < max_iterations:
        a, b = h[c1], h[c2]
        steep = (rx0(a, b) > r * (1 + 1e-12)) & ~conflict
        if not steep.any():
            break
        sweeps += 1
        e = np.flatnonzero(steep)
        deep = np.where(a >= b, c1, c2)[e]
        shallow = np.where(a >= b, c2, c1)[e]
        target = h[shallow] * up
        binds = floor[deep] > target
        # a floor never deepens a protected cell: two thalwegs one cell apart can be infeasible together
        # (200 m and 2000 m across one free cell), so such an edge is set aside and counted
        stuck = binds & protect[shallow]
        conflict[e[stuck]] = True
        go = ~stuck
        deep, shallow, target, binds = deep[go], shallow[go], target[go], binds[go]
        new = h.copy()
        np.minimum.at(new, deep, np.maximum(target, floor[deep]))
        new_floor = floor.copy()
        np.maximum.at(new_floor, shallow[binds], floor[deep[binds]] * down)
        new = np.maximum(new, new_floor)
        if np.array_equal(new, h) and np.array_equal(new_floor, floor) and not stuck.any():
            raise GeographyRefusal("smooth_rx0: stalled with steep edges left")
        h, floor = new, new_floor
    else:
        raise GeographyRefusal(f"smooth_rx0: not converged in {max_iterations} sweeps")
    live = ~conflict
    after = float(np.nanmax(rx0(h[c1[live]], h[c2[live]]))) if live.any() else 0.0
    area = np.asarray(mesh["areaCell"], np.float64)
    changed = keep & (h != h0)
    return h, {"rx0_max": r, "sweeps": sweeps, "cells_modified": int(changed.sum()),
               "rx0_before": before, "rx0_after": after, "conflict_edges": int(conflict.sum()),
               "rx0_conflict_max": float(np.max(rx0(h[c1[conflict]], h[c2[conflict]]))) if conflict.any() else 0.0,
               "volume_change_m3": float(np.sum(np.where(changed, (h - h0) * area, 0.0)))}
