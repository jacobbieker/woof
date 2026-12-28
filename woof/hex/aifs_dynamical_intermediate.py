"""AIFS Single and AIFS ENS from the dynamical.org Icechunk archives onto WPS intermediates.

``woof hex intermediate --source aifs-dynamical|aifs-ens-dynamical``: the
initial and lateral-boundary series of a global or regional hex run, read
from dynamical.org's virtual Icechunk stores (CC BY 4.0) instead of fetched
GRIB.  The store's chunks point at ECMWF's own open-data GRIB; they are decoded
on read (``gribberish``), so no GRIB file is staged and no engine decoder runs.

WHAT THIS DOOR OWNS:

* the archives (:data:`ARCHIVES`) and opening them anonymously;
* one WPS file per valid time (``--cycle`` + ``--hours`` + ``--interval-hours``,
  6 h steps, 360 h reach), the series ``woof hex init`` and ``woof hex lbc``
  read, written on the source's own 0.25-degree grid: whole globe with no box,
  or the ``--mesh-grid`` / ``--from-plan`` / ``--cull-region`` / ``--point``
  box plus a halo (the Met Office door's crop, shared);
* the variable map to the ECMWF-OD Vtable's records, the unit conversions, and
  what the archive does not carry (below);
* validation through the shared met check, and one receipt carrying the
  CC BY attribution, the store snapshot and every fill.

MAP.  Pressure levels (1000..50 hPa; 10 hPa has no humidity and is dropped):
``TT`` (degC to K), ``GHT`` (m), ``SPECHUMD`` (floored at 0), ``UU``, ``VV``.
Surface: 2 m ``TT`` and ``RH`` (from the 2 m dew point, Tetens), 10 m
``UU``/``VV``, ``PSFC``, ``PMSL``, ``SKINTEMP``, ``SOILHGT``, ``LANDSEA`` (the
land fraction thresholded at 0.5), two soil layers ``ST000007``/``ST007028``
and ``SM000007``/``SM007028`` (use ``--nfgsoillevels 2``).

NOT CARRIED, as the open-data GRIB door: no snow depth (``SNOW`` is written as
0, a bare-ground start; the snow-cover fraction is not turned into a depth), no
sea-ice cover (``SEAICE`` absent, the init's own default), no hydrometeors
(a clear-sky, dry-condensate start).  Soil moisture is NaN over water; it is
filled with the land mean of the window (the init masks soil by ``LANDSEA``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .met_names import met_name

SCHEMA = "gpuwm-hex.aifs-dynamical-intermediate/v1"
MAP_SOURCE = "ECMWF AIFS (dynamical.org)"
LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
SURFACE_LEVEL = 200100.0
MSL_LEVEL = 201300.0
STEP_HOURS = 6
MAX_HOUR = 360
HALO_CELLS = 3
GRID = {"south": -90.0, "west": -180.0, "dlat": 0.25, "dlon": 0.25, "nx": 1440, "ny": 721}
_VIRTUAL_CREDENTIALS = ("gs://ecmwf-open-data/", "s3://ecmwf-forecasts/")


@dataclass(frozen=True)
class Archive:
    """One dynamical.org virtual archive."""

    name: str
    dataset: str
    href: str
    description: str
    attribution: str
    members: int | None = None
    notes: str = ""
    #: the init times' step (hours): AIFS runs every 6 h
    cycle_hours: int = 6


ARCHIVES: Mapping[str, Archive] = {
    "aifs-dynamical": Archive(
        name="aifs-dynamical", dataset="ecmwf-aifs-single-forecast-virtual",
        href=("https://dynamical-ecmwf-aifs-single.s3.us-west-2.amazonaws.com/"
              "ecmwf-aifs-single-forecast-virtual/v0.2.0.icechunk"),
        description="ECMWF AIFS Single (dynamical.org virtual Icechunk, 0.25-degree, 6-hourly to 15 days)",
        attribution=("ECMWF AIFS Single forecast data processed by dynamical.org from ECMWF "
                     "Open Data (CC BY 4.0): https://dynamical.org/catalog/ecmwf-aifs-single-forecast-virtual/"),
    ),
    "aifs-ens-dynamical": Archive(
        name="aifs-ens-dynamical", dataset="ecmwf-aifs-ens-forecast-virtual",
        href=("https://dynamical-ecmwf-aifs-ens.s3.us-west-2.amazonaws.com/"
              "ecmwf-aifs-ens-forecast-virtual/v0.1.0.icechunk"),
        description="ECMWF AIFS ENS (dynamical.org virtual Icechunk, 51 members, 0.25-degree, 6-hourly)",
        attribution=("ECMWF AIFS ENS forecast data processed by dynamical.org from ECMWF "
                     "Open Data (CC BY 4.0): https://dynamical.org/catalog/ecmwf-aifs-ens-forecast-virtual/"),
        members=51, notes="--member N: 0 is the control, 1-50 the perturbed members",
    ),
}
AIFS_DYNAMICAL_SOURCES = tuple(ARCHIVES)


def _refuse(message: str) -> None:
    from .met_intermediate_door import GlobalIntermediateRefusal

    raise GlobalIntermediateRefusal(message)


# ---------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------
def open_archive(archive: Archive) -> tuple[Any, Any, dict[str, Any]]:
    """``(surface, pressure_level, facts)``: the anonymous read-only stores."""

    try:
        import icechunk
        import xarray as xr
    except ImportError as error:  # pragma: no cover - env
        _refuse(f"--source {archive.name} needs icechunk and xarray ({error})")
    try:
        import gribberish.zarr.codec  # noqa: F401  (registers the zarr codec)
    except ImportError:
        _refuse(f"--source {archive.name} decodes ECMWF's GRIB through the gribberish zarr codec; "
                f"install it (pip install 'gribberish>=1.13') -- it is not a woof default dependency")
    containers = {"gs://ecmwf-open-data/": icechunk.gcs_credentials(anonymous=True)}
    if archive.name == "aifs-dynamical":
        containers["s3://ecmwf-forecasts/"] = icechunk.s3_anonymous_credentials()
    repo = icechunk.Repository.open(
        icechunk.http_storage(archive.href),
        authorize_virtual_chunk_access=icechunk.containers_credentials(containers))
    session = repo.readonly_session("main")
    surface = xr.open_zarr(session.store, chunks=None)
    pressure = xr.open_zarr(session.store, group="pressure_level", chunks=None)
    facts = {"store": archive.href, "snapshot_id": str(session.snapshot_id),
             "dataset_id": surface.attrs.get("dataset_id"),
             "dataset_version": surface.attrs.get("dataset_version")}
    return surface, pressure, facts


# ---------------------------------------------------------------------------
# reading one lead
# ---------------------------------------------------------------------------
_SURFACE = {
    "t2": "temperature_2m", "td2": "dew_point_temperature_2m", "u10": "wind_u_10m",
    "v10": "wind_v_10m", "psfc": "pressure_surface", "pmsl": "pressure_reduced_to_mean_sea_level",
    "skin": "skin_temperature_surface", "st1": "soil_temperature_layer_1",
    "st2": "soil_temperature_layer_2", "sm1": "volumetric_soil_moisture_layer_1",
    "sm2": "volumetric_soil_moisture_layer_2",
}
_INVARIANT = {"orog": "geopotential_height_surface", "land": "land_sea_mask_surface"}
_PRESSURE = {"t": "temperature", "z": "geopotential_height", "q": "specific_humidity",
             "u": "wind_u", "v": "wind_v"}
_CELSIUS = {"t2", "td2", "skin", "st1", "st2", "t"}


def _crop_window(array: Any, crop: Any) -> np.ndarray:
    """The crop of an archive variable (north-first rows) as south-first float64."""

    ny = GRID["ny"]
    rows = slice(ny - 1 - crop.j1, ny - crop.j0)
    pieces = [np.asarray(array.isel(latitude=rows, longitude=segment).values, dtype=np.float64)
              for segment in crop.segments()]
    block = np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]
    return np.ascontiguousarray(block[::-1])


def _units(array: Any, name: str, want: str) -> None:
    got = str(array.attrs.get("units", ""))
    if got != want:
        _refuse(f"{name} is published in {got!r}, not the {want!r} this door converts from")


def read_lead(surface: Any, pressure: Any, *, init: datetime, lead: int, member: int | None,
              crop: Any, levels: Sequence[int]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``(surface slabs (ny, nx), pressure slabs (level, ny, nx))`` of one lead,
    south first, in the archive's units (degC, m, kg kg-1, Pa)."""

    when = {"init_time": np.datetime64(init.replace(tzinfo=None), "ns"),
            "lead_time": np.timedelta64(int(lead), "h")}
    if member is not None:
        when["ensemble_member"] = int(member)
    flat: dict[str, np.ndarray] = {}
    for key, name in _SURFACE.items():
        flat[key] = _crop_window(surface[name].sel(**when), crop)
    deep: dict[str, np.ndarray] = {}
    for key, name in _PRESSURE.items():
        picked = pressure[name].sel(**when).sel(pressure_level=list(levels))
        deep[key] = np.stack([_crop_window(picked.isel(pressure_level=i), crop)
                              for i in range(len(levels))])
    for key in _CELSIUS - {"t"}:
        _units(surface[_SURFACE[key]], _SURFACE[key], "degree_Celsius")
    _units(pressure["temperature"], "temperature", "degree_Celsius")
    _units(pressure["geopotential_height"], "geopotential_height", "m")
    return flat, deep


def read_invariants(surface: Any, *, init: datetime, member: int | None, crop: Any) -> dict[str, np.ndarray]:
    """Land mask and orography: published at lead 0, shared by every valid time."""

    when = {"init_time": np.datetime64(init.replace(tzinfo=None), "ns"),
            "lead_time": np.timedelta64(0, "h")}
    if member is not None:
        when["ensemble_member"] = int(member)
    return {key: _crop_window(surface[name].sel(**when), crop) for key, name in _INVARIANT.items()}


# ---------------------------------------------------------------------------
# the records
# ---------------------------------------------------------------------------
def relative_humidity(t_k: np.ndarray, td_k: np.ndarray) -> np.ndarray:
    """RH in percent from 2 m temperature and dew point (Tetens over water), 0..100."""

    def saturation(kelvin: np.ndarray) -> np.ndarray:
        celsius = kelvin - 273.15
        return 6.112 * np.exp(17.67 * celsius / (kelvin - 29.65))

    return np.clip(100.0 * saturation(td_k) / saturation(t_k), 0.0, 100.0)


def _record(name: str, units: str, description: str, level: float, values: np.ndarray) -> dict[str, Any]:
    return {"field": name, "units": units, "description": description, "level": float(level),
            "values": np.asarray(values, dtype=np.float32)}


def usable_levels(deep: Mapping[str, np.ndarray], levels: Sequence[int]) -> tuple[list[int], dict[int, str]]:
    """Levels whose five profile variables are all finite, and why the rest are not."""

    keep: list[int] = []
    dropped: dict[int, str] = {}
    for index, level in enumerate(levels):
        empty = [key for key, cube in deep.items() if not np.isfinite(cube[index]).all()]
        if empty:
            dropped[int(level)] = f"{', '.join(sorted(empty))} not published"
        else:
            keep.append(int(level))
    return keep, dropped


def lead_records(flat: Mapping[str, np.ndarray], deep: Mapping[str, np.ndarray],
                 levels: Sequence[int], invariants: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Every WPS record of one valid time, from slabs :func:`read_lead` returns."""

    records: list[dict[str, Any]] = []
    for index, hpa in enumerate(levels):
        pa = float(hpa) * 100.0
        records.append(_record("GHT", "m", "Height", pa, deep["z"][index]))
        records.append(_record("TT", "K", "Temperature", pa, deep["t"][index] + 273.15))
        records.append(_record("SPECHUMD", "kg kg-1", "Specific Humidity", pa,
                               np.maximum(deep["q"][index], 0.0)))
        records.append(_record("UU", "m s-1", "U", pa, deep["u"][index]))
        records.append(_record("VV", "m s-1", "V", pa, deep["v"][index]))
    t2, td2 = flat["t2"] + 273.15, flat["td2"] + 273.15
    records.append(_record("TT", "K", "Temperature at 2 m", SURFACE_LEVEL, t2))
    records.append(_record("RH", "%", "Relative Humidity at 2 m", SURFACE_LEVEL,
                           relative_humidity(t2, td2)))
    records.append(_record("UU", "m s-1", "U at 10 m", SURFACE_LEVEL, flat["u10"]))
    records.append(_record("VV", "m s-1", "V at 10 m", SURFACE_LEVEL, flat["v10"]))
    records.append(_record("PSFC", "Pa", "Surface Pressure", SURFACE_LEVEL, flat["psfc"]))
    records.append(_record("PMSL", "Pa", "Sea-level Pressure", MSL_LEVEL, flat["pmsl"]))
    records.append(_record("SKINTEMP", "K", "Skin temperature", SURFACE_LEVEL, flat["skin"] + 273.15))
    land = np.where(invariants["land"] >= 0.5, 1.0, 0.0)
    records.append(_record("LANDSEA", "proprtn", "Land/Sea flag", SURFACE_LEVEL, land))
    records.append(_record("SOILHGT", "m", "Terrain field of source analysis", SURFACE_LEVEL,
                           invariants["orog"]))
    records.append(_record("SNOW", "kg m-2", "Water Equivalent of Accumulated Snow Depth",
                           SURFACE_LEVEL, np.zeros_like(flat["t2"])))
    for layer, (t_name, m_name, span) in enumerate((("ST000007", "SM000007", "0-7"),
                                                    ("ST007028", "SM007028", "7-28")), start=1):
        records.append(_record(t_name, "K", f"T of {span} cm ground layer", SURFACE_LEVEL,
                               flat[f"st{layer}"] + 273.15))
        moisture = flat[f"sm{layer}"]
        wet = np.isfinite(moisture)
        fill = float(moisture[wet & (land > 0)].mean()) if (wet & (land > 0)).any() else 0.0
        records.append(_record(m_name, "m3 m-3", f"Soil moisture of {span} cm ground layer",
                               SURFACE_LEVEL, np.clip(np.where(wet, moisture, fill), 0.0, 1.0)))
    return records


# ---------------------------------------------------------------------------
# the door
# ---------------------------------------------------------------------------
@dataclass
class AifsRequest:
    archive: Archive
    cycle: datetime
    leads: tuple[int, ...]
    interval_hours: int
    out_dir: Path
    bounds: tuple[float, float, float, float] | None = None
    member: int | None = None
    prefix: str = "MET"
    target_basis: Mapping[str, Any] = field(default_factory=dict)


def _check_request(request: AifsRequest, surface: Any) -> None:
    archive = request.archive
    if request.cycle.hour % archive.cycle_hours or request.cycle.minute or request.cycle.second:
        _refuse(f"--cycle {request.cycle:%Y-%m-%dT%H:%M} is not an AIFS run: runs start at "
                f"00, 06, 12 and 18 UTC")
    for lead in request.leads:
        if lead % STEP_HOURS or lead > MAX_HOUR:
            _refuse(f"lead {lead} h is not a published AIFS step (every {STEP_HOURS} h to {MAX_HOUR} h); "
                    f"--hours / --interval-hours must land on them")
    if archive.members is None:
        if request.member is not None:
            _refuse(f"--member {request.member}: --source {archive.name} is deterministic")
    elif request.member is None or not 0 <= int(request.member) < archive.members:
        _refuse(f"--source {archive.name} needs --member N, 0 (control) to {archive.members - 1}")
    lat, lon = surface.latitude.values, surface.longitude.values
    if (lat.size, lon.size) != (GRID["ny"], GRID["nx"]) or lat[0] != 90.0 or lat[-1] != -90.0 or lon[0] != -180.0:
        _refuse(f"the {archive.dataset} grid is {lat.size}x{lon.size} from {lat[0]:g} N, {lon[0]:g} E, not the "
                f"north-first 721x1440 grid from -180 E this door reads")
    first, last = surface.init_time.values[[0, -1]]
    when = np.datetime64(request.cycle, "ns")
    if not (first <= when <= last) or when not in surface.init_time.values:
        _refuse(f"the {archive.dataset} archive holds runs {str(first)[:13]}Z to {str(last)[:13]}Z and "
                f"has no {request.cycle:%Y-%m-%dT%H}Z run")


def build_aifs_intermediates(request: AifsRequest, *, log: Callable[[str], None] = print,
                             opener: Callable[[Archive], tuple[Any, Any, dict[str, Any]]] | None = None
                             ) -> dict[str, Any]:
    from .met_intermediate_door import _partial, init_switches, refuse_occupied_out_dir, validate_intermediate
    from .metoffice_intermediate import Crop, RegularGrid, check_physical, crop_for, write_records

    archive = request.archive
    out_dir = Path(request.out_dir).expanduser().absolute()
    surface, pressure, facts = (opener or open_archive)(archive)
    _check_request(request, surface)
    refuse_occupied_out_dir(out_dir)
    grid = RegularGrid(**GRID)
    if request.bounds is None:
        crop = Crop(grid=grid, j0=0, j1=grid.ny - 1, columns=np.arange(grid.nx, dtype=np.int64),
                    halo_cells=0)
    else:
        crop = crop_for(grid, request.bounds, halo_cells=HALO_CELLS, what=archive.name)
    all_levels = sorted((int(v) for v in pressure.pressure_level.values), reverse=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"{archive.name}: {len(request.leads)} valid time(s) from the {request.cycle:%Y-%m-%dT%H}Z run, "
        f"{crop.ny}x{crop.nx} cells")
    invariants = read_invariants(surface, init=request.cycle, member=request.member, crop=crop)
    planned: list[tuple[Path, dict[str, Any]]] = []
    kept: list[int] | None = None
    dropped: dict[int, str] = {}
    try:
        for lead in request.leads:
            valid = request.cycle + timedelta(hours=int(lead))
            hdate = valid.strftime("%Y-%m-%d_%H:%M:%S")
            out = out_dir / met_name(request.prefix, f"{valid:%Y-%m-%d_%H}")
            flat, deep = read_lead(surface, pressure, init=request.cycle, lead=lead,
                                   member=request.member, crop=crop, levels=all_levels)
            keep, drop = usable_levels(deep, all_levels)
            if kept is not None and keep != kept:
                _refuse(f"f{lead:03d} has profile levels {keep}, the first lead {kept}; the series is one column")
            kept, dropped = keep, drop
            index = [all_levels.index(v) for v in keep]
            records = lead_records(flat, {k: v[index] for k, v in deep.items()}, keep, invariants)
            for item in records:
                check_physical(item)
            target = crop.target()
            write_records(_partial(out), [(target, records)], hdate=hdate, lead=lead)
            checked = validate_intermediate(_partial(out), hdate=hdate)
            checked["lead"] = lead
            planned.append((out, checked))
            log(f"WROTE {out.name}: {checked['field_records']} records, "
                f"{checked['profile_levels']} profile levels")
        switches = init_switches(SimpleNamespace(use_spechumd="yes"), [c for _o, c in planned])
    except BaseException:
        for lead in request.leads:
            valid = request.cycle + timedelta(hours=int(lead))
            _partial(out_dir / met_name(request.prefix, f"{valid:%Y-%m-%d_%H}")).unlink(missing_ok=True)
        raise
    files = []
    for out, checked in planned:
        os.replace(_partial(out), out)
        checked["path"] = str(out)
        files.append(checked)
    receipt = {
        "schema": SCHEMA, "source": archive.name, "source_description": archive.description,
        "attribution": archive.attribution,
        "licence": {"name": LICENCE, "url": LICENCE_URL,
                    "terms": "CC BY 4.0: credit ECMWF and dynamical.org, link the licence, "
                             "indicate changes (regridding none; unit conversions below)"},
        "archive": facts, "cycle": f"{request.cycle:%Y-%m-%d_%H:%M:%S}", "member": request.member,
        "leads": list(request.leads), "interval_hours": int(request.interval_hours),
        "valid_times": [item["valid_time"] for item in files],
        "source_grid": grid.as_dict(), "regridding": "none: the 0.25-degree grid is written as is",
        "box": ({"south_west_north_east": list(request.bounds), "basis": dict(request.target_basis),
                 "halo_cells": HALO_CELLS, "crop": crop.as_dict()} if request.bounds else "global"),
        "levels": {"isobaric_hpa": kept, "not_written": {str(k): v for k, v in dropped.items()}},
        "conversions": {
            "TT/SKINTEMP/ST*": "degC + 273.15", "GHT": "geopotential_height (m) as published",
            "SPECHUMD": "specific_humidity, floored at 0",
            "RH 2 m": "100 es(Td)/es(T), Tetens es = 6.112 exp(17.67 C/(K - 29.65)), clipped 0..100",
            "LANDSEA": "land_sea_mask_surface >= 0.5 -> 1, else 0 (lead 0)",
            "SOILHGT": "geopotential_height_surface (lead 0)",
        },
        "fills": {
            "SNOW": "0 everywhere: the archive publishes snow cover, not depth (a bare-ground start)",
            "SM000007/SM007028": "NaN over water filled with the window's land mean (init masks by LANDSEA)",
        },
        "not_carried": ["SEAICE", "SNOWH", "hydrometeors (a dry-condensate start)"],
        "files": files, "init_switches": switches,
        "init_switches_note": "soil is two layers: pass --nfgsoillevels 2 (init_switches)",
    }
    path = out_dir / "intermediate-receipt.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8", newline="\n")
    log(f"RECEIPT {path}")
    return receipt


# ---------------------------------------------------------------------------
# argparse glue (the parser lives in hrrr_intermediate)
# ---------------------------------------------------------------------------
def request_from_arguments(arguments: argparse.Namespace) -> AifsRequest:
    from .hrrr_intermediate import DEFAULT_MARGIN_KM, parse_cycle
    from .met_intermediate_door import parse_lead_range
    from .metoffice_intermediate import mesh_bounds
    from .wrfout_intermediate import bounds_from_arguments

    archive = ARCHIVES[str(arguments.source).strip().lower()]
    foreign = [flag for flag, attribute in (
        ("--grib-dir", "grib_dir"), ("--vtable", "vtable"), ("--decoder", "decoder"),
        ("--spacing-deg", "spacing_deg"), ("--wrfout-glob", "wrfout_glob"),
        ("--input-dir", "input_dir"), ("--supplement-dir", "supplement_dir"),
    ) if getattr(arguments, attribute, None) is not None]
    if foreign:
        _refuse(f"{', '.join(foreign)} belong to another --source; --source {archive.name} reads the "
                f"dynamical.org store directly and writes the source's own grid")
    if getattr(arguments, "cycle", None) is None:
        _refuse(f"--source {archive.name} needs --cycle; it has no default")
    mesh = getattr(arguments, "mesh_grid", None) or getattr(arguments, "grid", None)
    margin = float(getattr(arguments, "margin_km", None) if getattr(arguments, "margin_km", None) is not None
                   else DEFAULT_MARGIN_KM)
    others = [getattr(arguments, a, None) for a in ("from_plan", "cull_region", "point")]
    bounds = basis = None
    if mesh is not None:
        if any(v is not None for v in others):
            _refuse("a mesh and --from-plan/--cull-region/--point were both given; the box comes from one")
        bounds, basis = mesh_bounds(Path(mesh), margin)
        basis["margin_km"] = margin
    elif any(v is not None for v in others):
        bounds, basis = bounds_from_arguments(arguments)
    interval = getattr(arguments, "interval_hours", None)
    interval = STEP_HOURS if interval is None else int(interval)
    leads = parse_lead_range(getattr(arguments, "hours", None), interval)
    member = getattr(arguments, "member", None)
    return AifsRequest(
        archive=archive, cycle=parse_cycle(arguments.cycle), leads=leads, interval_hours=interval,
        out_dir=Path(arguments.out_dir), bounds=bounds,
        member=None if member is None else int(member),
        prefix=str(getattr(arguments, "prefix", "MET") or "MET"), target_basis=basis or {})


def run_aifs_dynamical_intermediate(arguments: argparse.Namespace) -> int:
    request = request_from_arguments(arguments)
    receipt = build_aifs_intermediates(request)
    switches = receipt["init_switches"]
    out_dir = Path(request.out_dir).expanduser().absolute()
    flags = (f"--nfglevels {switches['--nfglevels']} --nfgsoillevels {switches['--nfgsoillevels']} "
             f"--use-spechumd {switches['--use-spechumd']} --extrap-airtemp {switches['--extrap-airtemp']}")
    summary: dict[str, Any] = {
        "files": [item["path"] for item in receipt["files"]],
        "receipt": str(out_dir / "intermediate-receipt.json"),
        "attribution": receipt["attribution"], "init_switches": switches,
        "next": f"woof hex init --met {receipt['files'][0]['path']} ... {flags}",
    }
    if len(receipt["files"]) > 1:
        summary["next_lbc"] = (
            f"woof hex lbc --grid INIT.nc --met-dir {out_dir} --out-dir LBC --start-time "
            f"{receipt['valid_times'][0]} --stop-time {receipt['valid_times'][-1]} "
            f"--nfglevels {switches['--nfglevels']} --use-spechumd {switches['--use-spechumd']} "
            f"--extrap-airtemp {switches['--extrap-airtemp']}")
    print(json.dumps(summary, indent=2))
    return 0


__all__ = ["AIFS_DYNAMICAL_SOURCES", "ARCHIVES", "AifsRequest", "build_aifs_intermediates",
           "lead_records", "open_archive", "read_lead", "relative_humidity", "request_from_arguments",
           "run_aifs_dynamical_intermediate", "usable_levels"]
