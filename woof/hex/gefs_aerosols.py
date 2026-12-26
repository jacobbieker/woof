"""WOOF's own conversion of NOAA GEFS-Aerosols for ``--aerosol-inputs gefs-aerosols`` (opt-in).

WHAT IT IS FOR. ufs-community/MPAS-Model 85a3243e (pull request 320) reads GEFS-Aerosols smoke and dust first
guesses from the same WPS intermediates as the meteorology: SULPH, OMHO, OMHI, BCHO, BCHI and DUST1..DUST5, as
mixing ratios (kg/kg) on the intermediate's own levels (woof.hex.mpasphys.rrfs.cold_start_rrfs.aerosol_inputs).
The fork ships no recipe that makes those fields. This module is WOOF's recipe, not the fork's and not NOAA's:
every record it writes, every receipt and the docs (docs/public/FORK.md) say so. NOAA's NODD terms ask that
modified data is never presented as original NOAA data (woof/hex/data/gefs-aerosols.v1.json, ``licence``).

THE SOURCE (table ``woof/hex/data/gefs-aerosols.v1.json``, checked against the live bucket 2026-12-24).
NOAA's public GEFS bucket (noaa-gefs-pds, AWS open data) carries the GEFS-Aerosols run as
``gefs.YYYYMMDD/HH/chem/pgrb2ap5/gefs.chem.tHHz.a3d_0p50.fFFF.grib2``: four cycles a day, leads 0-120 h every
3 h, 0.5 degree, PMTF/PMTC mass concentrations in ug/m3 on the 64 FV3 hybrid layers (``1 hybrid level`` is the
lowest). The file carries no pressure, temperature or vertical coordinate. Only the ten records per layer
pull request 320 reads are moved (byte ranges from the ``.idx``; the sea salt is not).

THE CONVERSION (all float64, written as float32):

1. layer pressure: p_k = ak_k + bk_k * ps at the 65 interfaces (GEFS v12's global_hyblev.l65.txt, the table's
   ``vertical_coordinate``), and the layer's full-level pressure 0.5 * (p_k + p_k+1), as UPP computes the
   pressure the concentrations were made with (INITPOST_NETCDF.f). ``ps`` is the control member gec00's
   surface pressure at the same cycle and lead: the aerosol run publishes none of its own.
2. air density: rho = p / (Rd T (1 + 0.608 max(q, 1e-15))), UPP's moist RHOMID with which the model's ug/kg
   became the published ug/m3 (MDLFLD.f: DUST * RHOMID), so this inverts the published number with UPP's own
   rule. T and q are gec00's on its isobaric levels (pgrb2a + pgrb2b, 1-1000 hPa), linear in ln p to the layer
   pressure, held constant beyond the first and last level.
3. mixing ratio on the layers: c * 1e-9 / rho (kg/kg).
4. onto the intermediate's own isobaric levels (its TT levels): linear in ln p between layers, the lowest
   layer's value below it, the top layer's above.
5. in time: GEFS-Aerosols is 3-hourly; an intermediate between two leads gets the two leads' mixing ratios
   blended linearly in time.

The records go on the source's own 0.5-degree latitude-longitude grid, cropped to the mesh (plus
:data:`MARGIN_CELLS`), appended to a copy of the intermediate: each WPS record carries its own grid and the
producer interpolates every record from its own (metoffice_intermediate does the same). An intermediate that
already carries all ten fields is used unchanged; one that carries some of them is refused.

One cycle serves a whole series: the newest cycle at or before the series' first time whose last needed lead is
published (:func:`choose_cycle`). The downloads are cached under the hex cache root (``gefs-aerosols/``).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

TABLE = Path(__file__).with_name("data") / "gefs-aerosols.v1.json"
FORMAT = "%Y-%m-%d_%H:%M:%S"
#: Source cells kept beyond the mesh on every side (the producer's 16-point stencil reaches two).
MARGIN_CELLS = 4
#: How many cycles before the series' first time are tried for one that is published.
CYCLES_BACK = 4
MAP_SOURCE = "WOOF conversion of GEFS-Aerosols"
UNITS = "kg kg-1"
SURFACE_LEVEL = 200100.0


class GefsAerosolsError(ValueError):
    """The GEFS-Aerosols fields could not be made: what breaks, and what fixes it."""


@lru_cache(maxsize=1)
def load_table() -> dict[str, Any]:
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    vertical = table["vertical_coordinate"]
    if len(vertical["ak_pa"]) != table["levels"] + 1 or len(vertical["bk"]) != table["levels"] + 1:
        raise GefsAerosolsError(f"{TABLE}: the vertical coordinate needs {table['levels'] + 1} interfaces")
    return table


def table_sha256() -> str:
    return hashlib.sha256(TABLE.read_bytes()).hexdigest()


def fields() -> tuple[str, ...]:
    return tuple(row["field"] for row in load_table()["species"])


# --------------------------------------------------------------------------------------------------------------
# the arithmetic (pure NumPy; graded against an independent column-by-column computation in
# components/hex/tests/test_gefs_aerosols.py)
# --------------------------------------------------------------------------------------------------------------
def full_level_pressure(ps: np.ndarray, ak: Sequence[float], bk: Sequence[float]) -> np.ndarray:
    """Layer pressures (Pa), lowest layer first: 0.5 * (p_k + p_k+1) with p_k = ak_k + bk_k * ps."""
    ps = np.asarray(ps, dtype=np.float64)
    a = np.asarray(ak, dtype=np.float64).reshape((-1,) + (1,) * ps.ndim)
    b = np.asarray(bk, dtype=np.float64).reshape((-1,) + (1,) * ps.ndim)
    interfaces = a + b * ps[None]
    return 0.5 * (interfaces[:-1] + interfaces[1:])


def log_pressure_interp(values: np.ndarray, p_source: np.ndarray, p_target: np.ndarray) -> np.ndarray:
    """``values`` (K, ...) at pressures ``p_source`` ((K,) or (K, ...)) onto ``p_target`` ((M,) or (M, ...)).

    Linear in ln p between the two source levels that bracket each target, the nearest end level's value beyond
    them. The source pressures must be strictly monotonic in every column (either direction).
    """
    values = np.asarray(values, dtype=np.float64)
    shape = values.shape[1:]
    p_source = np.asarray(p_source, dtype=np.float64)
    p_target = np.asarray(p_target, dtype=np.float64)
    if p_source.ndim == 1:
        p_source = np.broadcast_to(p_source.reshape((-1,) + (1,) * len(shape)), values.shape)
    if p_target.ndim == 1:
        p_target = np.broadcast_to(p_target.reshape((-1,) + (1,) * len(shape)), (p_target.size,) + shape)
    if p_source.shape != values.shape or p_target.shape[1:] != shape:
        raise GefsAerosolsError("source values, source pressures and target pressures do not share columns")
    if values.shape[0] > 1:
        steps = np.diff(p_source, axis=0)
        if not ((steps < 0).all() or (steps > 0).all()):
            raise GefsAerosolsError("source pressures are not strictly monotonic in every column")
        if steps.flat[0] > 0:            # highest pressure (the lowest level) first
            values, p_source = values[::-1], p_source[::-1]
    levels = values.shape[0]
    log_source = np.log(p_source)
    out = np.empty(p_target.shape, dtype=np.float64)
    for m in range(p_target.shape[0]):
        target = p_target[m]
        above = np.count_nonzero(p_source > target[None], axis=0)      # levels below the target (higher p)
        lo = np.clip(above - 1, 0, levels - 1)[None]
        hi = np.clip(above, 0, levels - 1)[None]
        v_lo = np.take_along_axis(values, lo, 0)[0]
        v_hi = np.take_along_axis(values, hi, 0)[0]
        x_lo = np.take_along_axis(log_source, lo, 0)[0]
        x_hi = np.take_along_axis(log_source, hi, 0)[0]
        span = x_hi - x_lo
        inside = span != 0.0
        weight = np.where(inside, (np.log(target) - x_lo) / np.where(inside, span, 1.0), 0.0)
        out[m] = v_lo + weight * (v_hi - v_lo)
    return out


def air_density(pressure: np.ndarray, temperature: np.ndarray, humidity: np.ndarray, table=None) -> np.ndarray:
    """UPP's RHOMID: p / (Rd T (1 + 0.608 max(q, qmin))) in kg/m3."""
    rule = (table or load_table())["density"]
    q = np.maximum(np.asarray(humidity, dtype=np.float64), rule["qmin"])
    return np.asarray(pressure, dtype=np.float64) / (
        rule["rd"] * np.asarray(temperature, dtype=np.float64) * (1.0 + rule["d608"] * q))


@dataclass(frozen=True)
class LeadFields:
    """One lead's inputs on the cropped grid, south row first: concentrations (ug/m3) on the 64 layers
    (lowest first), the surface pressure and the isobaric temperature and humidity."""

    concentration: Mapping[str, np.ndarray]
    surface_pressure: np.ndarray
    temperature_levels: np.ndarray
    temperature: np.ndarray
    humidity_levels: np.ndarray
    humidity: np.ndarray


def mixing_ratios(lead: LeadFields, target_levels: Sequence[float], table=None) -> dict[str, np.ndarray]:
    """Every species' mixing ratio (kg/kg, float64) on ``target_levels`` (Pa): steps 1-4 of the module text."""
    table = table or load_table()
    vertical = table["vertical_coordinate"]
    layers = full_level_pressure(lead.surface_pressure, vertical["ak_pa"], vertical["bk"])
    temperature = log_pressure_interp(lead.temperature, lead.temperature_levels, layers)
    humidity = log_pressure_interp(lead.humidity, lead.humidity_levels, layers)
    rho = air_density(layers, temperature, humidity, table)
    out = {}
    for name, concentration in lead.concentration.items():
        ratio = np.asarray(concentration, dtype=np.float64) * 1.0e-9 / rho
        out[name] = log_pressure_interp(ratio, layers, np.asarray(target_levels, dtype=np.float64))
    return out


# --------------------------------------------------------------------------------------------------------------
# cycles, leads and objects
# --------------------------------------------------------------------------------------------------------------
def parse_time(text: str) -> datetime:
    return datetime.strptime(str(text), FORMAT)


def leads_for(cycle: datetime, valid: datetime, table=None) -> tuple[int, int, float]:
    """``(lead0, lead1, weight)``: the published leads around ``valid`` and lead1's weight in the blend."""
    table = table or load_table()
    step = int(table["lead_step_hours"])
    hours = (valid - cycle).total_seconds() / 3600.0
    if hours < 0:
        raise GefsAerosolsError(f"{valid:{FORMAT}} is before the GEFS-Aerosols cycle {cycle:%Y-%m-%dT%H}Z")
    first = int(math.floor(hours / step)) * step
    second = first if first == hours else first + step
    if second > int(table["max_lead_hours"]):
        raise GefsAerosolsError(
            f"{valid:{FORMAT}} is {hours:g} h after the {cycle:%Y-%m-%dT%H}Z GEFS-Aerosols cycle; its leads end at "
            f"{table['max_lead_hours']} h")
    return first, second, (0.0 if second == first else (hours - first) / step)


def object_key(kind: str, cycle: datetime, lead: int, table=None) -> str:
    table = table or load_table()
    return table["objects"][kind].format(date=f"{cycle:%Y%m%d}", hour=f"{cycle:%H}", lead=int(lead))


def object_url(kind: str, cycle: datetime, lead: int, table=None) -> str:
    table = table or load_table()
    return f"{table['bucket']}/{object_key(kind, cycle, lead, table)}"


def _index_url(kind: str, cycle: datetime, lead: int, table) -> str:
    # The chem objects end in .grib2 and their index is <object>.idx; the atmosphere objects have no suffix.
    return object_url(kind, cycle, lead, table) + ".idx"


def http_exists(url: str, timeout: float = 30.0) -> bool:
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen
    try:
        with urlopen(Request(url, method="HEAD", headers={"User-Agent": "woof-gefs-aerosols"}), timeout=timeout):
            return True
    except HTTPError as error:
        if error.code in (403, 404):
            return False
        raise
    except URLError as error:
        raise GefsAerosolsError(f"{url}: {error.reason}") from error


def choose_cycle(first: datetime, last: datetime, *, exists: Callable[[str], bool] = http_exists,
                 table=None) -> datetime:
    """The newest GEFS-Aerosols cycle at or before ``first`` whose leads through ``last`` are published (the chem
    object and the control member's two atmosphere objects of the last lead the series needs)."""
    table = table or load_table()
    hours = sorted(int(h) for h in table["cycle_hours"])
    base = first.replace(minute=0, second=0, microsecond=0)
    while base.hour not in hours:
        base -= timedelta(hours=1)
    tried = []
    for back in range(CYCLES_BACK + 1):
        cycle = base - timedelta(hours=6 * back)
        try:
            lead = max(leads_for(cycle, last, table)[:2])
        except GefsAerosolsError as error:
            tried.append(str(error))
            continue
        urls = [_index_url(kind, cycle, lead, table) for kind in ("chem", "atmos_a", "atmos_b")]
        if all(exists(url) for url in urls):
            return cycle
        tried.append(f"{cycle:%Y-%m-%dT%H}Z lead {lead}: not all of {', '.join(urls)} are published")
    raise GefsAerosolsError("no GEFS-Aerosols cycle covers " f"{first:{FORMAT}}..{last:{FORMAT}}: " + "; ".join(tried))


def declarations(table=None) -> dict[str, dict[str, Any]]:
    """The ``.idx`` record selection of every cached file of a lead, by file name."""
    table = table or load_table()
    out: dict[str, dict[str, Any]] = {}
    for row in table["species"]:
        detail = "aerosol=" + re.escape(row["idx_aerosol"]) + ":aerosol_size " + (
            re.escape(row["idx_size"]) if row["idx_size"] else ".*")
        out[f"{row['field']}.grib2"] = {"object": "chem", "messages": int(table["levels"]),
                                        "select": [[row["idx_var"], "[0-9]+ hybrid level", detail]]}
    atmosphere = table["atmosphere"]
    out["atmos_a.grib2"] = {"object": "atmos_a", "messages": None,
                            "select": [atmosphere["surface_pressure"]["idx"], atmosphere["temperature"]["idx"]]}
    out["atmos_b.grib2"] = {"object": "atmos_b", "messages": None,
                            "select": [atmosphere["temperature"]["idx"], atmosphere["specific_humidity"]["idx"]]}
    return out


def cache_root() -> Path:
    from .assets import hex_cache_root
    return hex_cache_root() / "gefs-aerosols"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_lead(cycle: datetime, lead: int, *, root: Path | None = None, progress=None, table=None) -> dict[str, Any]:
    """Every file of one lead, in the cache (moved once; a cached file is reused when its digest still holds)."""
    from ..record_index import download_records, grib_messages

    table = table or load_table()
    folder = Path(root or cache_root()) / f"{cycle:%Y%m%d%H}" / f"f{int(lead):03d}"
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, wanted in declarations(table).items():
        path = folder / name
        sidecar = folder / (name + ".json")
        url = object_url(wanted["object"], cycle, lead, table)
        declaration = {"format": "ncep-idx", "select": wanted["select"],
                       "why": "the records WOOF's GEFS-Aerosols conversion reads"}
        record = None
        if path.is_file() and sidecar.is_file():
            try:
                record = json.loads(sidecar.read_text(encoding="utf-8"))
            except ValueError:
                record = None
            if not isinstance(record, dict) or record.get("sha256") != _sha256(path) \
                    or record.get("select") != wanted["select"]:
                record = None
        if record is None:
            if progress:
                progress(f"gefs-aerosols: {url} ({name})")
            download_records(url, url + ".idx", path, declaration=declaration)
            messages = grib_messages(path)
            if wanted["messages"] is not None and messages != wanted["messages"]:
                path.unlink(missing_ok=True)
                raise GefsAerosolsError(f"{url}: {messages} records match {wanted['select']}, not "
                                        f"{wanted['messages']} (one per hybrid layer)")
            record = {"url": url, "select": wanted["select"], "bytes": path.stat().st_size,
                      "sha256": _sha256(path), "messages": messages}
            sidecar.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        files[name] = {"path": str(path), **record}
    return files


# --------------------------------------------------------------------------------------------------------------
# decode and crop
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Crop:
    """Rows and columns of the 0.5-degree source grid kept for a mesh, south row first."""

    rows_north_first: tuple[int, ...]
    columns: tuple[int, ...]
    south: float
    west: float

    @property
    def ny(self) -> int:
        return len(self.rows_north_first)

    @property
    def nx(self) -> int:
        return len(self.columns)


def mesh_extent(mesh: Path) -> tuple[np.ndarray, np.ndarray]:
    """Cell latitudes and longitudes (degrees) of an MPAS grid, static or init file."""
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(mesh)) as dataset:
        lat = np.degrees(np.asarray(dataset.variables["latCell"][:], dtype=np.float64))
        lon = np.degrees(np.asarray(dataset.variables["lonCell"][:], dtype=np.float64))
    return lat, lon


def crop_for(lat: np.ndarray, lon: np.ndarray, latitude_axis: np.ndarray, longitude_axis: np.ndarray,
             margin: int = MARGIN_CELLS) -> Crop:
    """The source rows and columns that cover every cell (``lat``, ``lon`` in degrees) plus ``margin`` cells.

    Longitudes go east from the west edge of the smallest arc holding every cell; a mesh that needs the whole
    circle keeps every column."""
    latitude_axis = np.asarray(latitude_axis, dtype=np.float64)
    longitude_axis = np.asarray(longitude_axis, dtype=np.float64) % 360.0
    nx = longitude_axis.size
    dlon = 360.0 / nx
    dlat = abs(float(latitude_axis[1] - latitude_axis[0]))
    south = max(-90.0, float(lat.min()) - margin * dlat)
    north = min(90.0, float(lat.max()) + margin * dlat)
    rows = np.nonzero((latitude_axis >= south - 1e-9) & (latitude_axis <= north + 1e-9))[0]
    # the latitude rows that bracket the edge as well, so every cell lies inside
    rows = np.arange(max(0, rows.min() - 1), min(latitude_axis.size, rows.max() + 2))
    order = rows[np.argsort(-latitude_axis[rows])]           # north first, as stored
    points = np.sort(np.asarray(lon, dtype=np.float64) % 360.0)
    gaps = np.diff(np.concatenate([points, points[:1] + 360.0]))
    widest = int(np.argmax(gaps))
    west = points[(widest + 1) % points.size]
    width = (points[widest] - west) % 360.0
    if width + 2 * (margin + 1) * dlon >= 360.0 - dlon:
        first, count = 0, nx
    else:
        edge = (west - margin * dlon) % 360.0
        below = np.nonzero(longitude_axis <= edge + 1e-9)[0]
        first = int(below[np.argmax(longitude_axis[below])]) if below.size else int(np.argmax(longitude_axis))
        count = int(math.ceil((width + 2 * margin * dlon) / dlon)) + 2
    columns = tuple(int((first + k) % nx) for k in range(min(count, nx)))
    start = float(longitude_axis[columns[0]])
    return Crop(tuple(int(r) for r in order), columns, float(latitude_axis[order].min()),
                start - 360.0 if start > 180.0 else start)


def _stack(path: Path, select: list[dict[str, Any]], out: Path):
    from ..grib2_stack import stack_grib2
    out.parent.mkdir(parents=True, exist_ok=True)
    return {item.key: item for item in stack_grib2(path, select, out)}


def _select(key: str, row: Mapping[str, Any], level_type: int, aerosol=None) -> dict[str, Any]:
    return {"key": key, "discipline": int(row["discipline"]), "category": int(row["category"]),
            "parameter": int(row["parameter"]), "constituent_type": None, "aerosol_type": aerosol,
            "level_type": int(level_type), "levels": None}


def _ordered(item) -> tuple[np.ndarray, np.ndarray]:
    levels = np.asarray(item.levels, dtype=np.float64)
    order = np.argsort(levels)
    return levels[order], np.asarray(item.array)[order]


def decode_lead(files: Mapping[str, Mapping[str, Any]], work: Path, mesh_lat: np.ndarray, mesh_lon: np.ndarray,
                table=None) -> tuple[LeadFields, Crop]:
    """One lead's fields cropped to the mesh, through the CPU bridge's GRIB2 decoder (woof.grib2_stack)."""
    table = table or load_table()
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    atmosphere = table["atmosphere"]
    a = _stack(Path(files["atmos_a.grib2"]["path"]),
               [_select("ps", atmosphere["surface_pressure"], atmosphere["surface_pressure"]["level_type"]),
                _select("t", atmosphere["temperature"], atmosphere["temperature"]["level_type"])], work / "a")
    b = _stack(Path(files["atmos_b.grib2"]["path"]),
               [_select("t", atmosphere["temperature"], atmosphere["temperature"]["level_type"]),
                _select("q", atmosphere["specific_humidity"], atmosphere["specific_humidity"]["level_type"])],
               work / "b")
    reference = a["ps"]
    crop = crop_for(mesh_lat, mesh_lon, reference.latitude, reference.longitude)
    rows, columns = np.asarray(crop.rows_north_first), np.asarray(crop.columns)

    def cut(item) -> tuple[np.ndarray, np.ndarray]:
        if item.projection is not None or item.latitude.shape != reference.latitude.shape \
                or not np.array_equal(item.latitude, reference.latitude) \
                or not np.array_equal(item.longitude, reference.longitude):
            raise GefsAerosolsError(f"{item.file}: not on the control member's 0.5-degree grid")
        levels, values = _ordered(item)
        return levels, values[:, rows][:, :, columns][:, ::-1]      # south row first

    _, ps = cut(reference)
    t_a, temp_a = cut(a["t"])
    t_b, temp_b = cut(b["t"])
    t_levels = np.concatenate([t_a, t_b])
    if np.unique(t_levels).size != t_levels.size:
        raise GefsAerosolsError("the control member's two atmosphere files repeat a temperature level")
    order = np.argsort(t_levels)
    temperature = np.concatenate([temp_a, temp_b])[order]
    q_levels, humidity = cut(b["q"])
    concentration = {}
    for row in table["species"]:
        name = f"{row['field']}.grib2"
        stacked = _stack(Path(files[name]["path"]),
                         [_select("c", row, 105, aerosol=int(row["aerosol_type"]))], work / row["field"])["c"]
        levels, values = cut(stacked)
        if not np.array_equal(levels, np.arange(1, int(table["levels"]) + 1, dtype=np.float64)):
            raise GefsAerosolsError(f"{files[name]['url']}: hybrid layers {levels.tolist()} are not 1..{table['levels']}")
        concentration[row["field"]] = np.array(values, dtype=np.float32)
    lead = LeadFields(concentration, np.array(ps[0], dtype=np.float32), t_levels[order], temperature.astype(np.float32),
                      q_levels, humidity.astype(np.float32))
    shutil.rmtree(work, ignore_errors=True)
    return lead, crop


# --------------------------------------------------------------------------------------------------------------
# the intermediate
# --------------------------------------------------------------------------------------------------------------
def receipt_cycle(receipt: Path) -> datetime | None:
    """The GEFS-Aerosols cycle an init's receipt records (``aerosol_inputs.conversion.cycle``), or None."""
    try:
        document = json.loads(Path(receipt).read_text(encoding="utf-8"))
        text = document["aerosol_inputs"]["conversion"]["cycle"]
        return datetime.strptime(text, "%Y-%m-%dT%HZ")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def intermediate_levels(met: Path) -> dict[str, Any]:
    """The intermediate's byte order, date, isobaric levels and the GEFS-Aerosols fields it already carries."""
    from .wps_intermediate import WpsIntermediateReader

    names = set(fields())
    levels, present, native = set(), set(), False
    first = None
    with WpsIntermediateReader(met) as reader:
        endian = reader.endian
        for record in reader.iter_fields(load_values=False):
            first = first or record
            if record.field == "TT" and float(record.level) != SURFACE_LEVEL:
                levels.add(float(record.level))
            if record.field == "PRES" and float(record.level) != SURFACE_LEVEL:
                native = True
            if record.field in names:
                present.add(record.field)
    if first is None:
        raise GefsAerosolsError(f"{met} holds no field records")
    return {"endian": endian, "hdate": first.valid_time, "xfcst": first.forecast_hour,
            "levels": sorted(levels, reverse=True), "present": present, "native": native}


def append_records(met: Path, out: Path, ratios: Mapping[str, np.ndarray], levels: Sequence[float], crop: Crop,
                   inventory: Mapping[str, Any], cycle: datetime, table=None) -> None:
    """A copy of ``met`` with every species at every level appended, on the cropped source grid."""
    from .hrrr_intermediate import LatLonTarget, wps_record_bytes

    table = table or load_table()
    grid = table["grid"]
    target = LatLonTarget(south=crop.south, west=crop.west, dlat=float(grid["dlat"]), dlon=float(grid["dlon"]),
                          nx=crop.nx, ny=crop.ny)
    description = f"WOOF conversion of GEFS-Aerosols {cycle:%Y%m%d%H}Z"
    temporary = out.with_name(out.name + ".partial")
    shutil.copyfile(met, temporary)
    with temporary.open("ab") as handle:
        for row in table["species"]:
            values = ratios[row["field"]]
            for k, level in enumerate(levels):
                handle.write(wps_record_bytes(
                    hdate=str(inventory["hdate"]), xfcst=float(inventory["xfcst"]), map_source=MAP_SOURCE,
                    field_name=row["field"], units=UNITS, description=description, level=float(level),
                    target=target, values=values[k].astype(np.float32), earth_radius_km=float(grid["earth_radius_km"]),
                    endian=inventory["endian"]))
    temporary.replace(out)


@dataclass
class GefsAerosolSource:
    """Attaches WOOF's GEFS-Aerosols fields to the intermediates of one series (an init, or a boundary series).

    ``times`` are every valid time the series will ask for (``YYYY-MM-DD_HH:MM:SS``); the cycle is chosen for
    all of them at the first :meth:`attach`."""

    mesh: Path
    times: Sequence[str]
    work: Path
    cache: Path | None = None
    progress: Callable[[str], None] | None = None
    exists: Callable[[str], bool] = http_exists
    fetch: Callable[..., dict[str, Any]] = fetch_lead
    decode: Callable[..., tuple[LeadFields, Crop]] = decode_lead
    cycle: datetime | None = None
    #: A cycle an earlier step of the same run chose (the init's, read from its receipt): kept when it still covers
    #: every time and is published, so a start and its boundaries come from one GEFS-Aerosols run.
    pinned_cycle: datetime | None = None
    attached: list[dict[str, Any]] = field(default_factory=list)
    _leads: dict[int, tuple[LeadFields, Crop, dict[str, Any]]] = field(default_factory=dict)
    _mesh: tuple[np.ndarray, np.ndarray] | None = None

    def _lead(self, lead: int):
        if lead not in self._leads:
            files = self.fetch(self.cycle, lead, root=self.cache, progress=self.progress)
            if self._mesh is None:
                self._mesh = mesh_extent(self.mesh)
            fields_, crop = self.decode(files, Path(self.work) / f"decode-f{lead:03d}", *self._mesh)
            self._leads[lead] = (fields_, crop, files)
            for kept in sorted(self._leads)[:-2]:     # a series walks forward: two leads in hand at once
                if kept != lead:
                    del self._leads[kept]
        return self._leads[lead]

    def _pinned(self, first: datetime, last: datetime) -> datetime | None:
        cycle = self.pinned_cycle
        if cycle is None or cycle > first:
            return None
        try:
            lead = max(leads_for(cycle, last)[:2])
        except GefsAerosolsError:
            return None
        table = load_table()
        if all(self.exists(_index_url(kind, cycle, lead, table)) for kind in ("chem", "atmos_a", "atmos_b")):
            return cycle
        return None

    def attach(self, when: str, met: Path) -> Path:
        met = Path(met)
        inventory = intermediate_levels(met)
        wanted = set(fields())
        if inventory["present"] == wanted:
            self.attached.append({"valid_time": when, "path": str(met), "fields": "the intermediate's own"})
            return met
        if inventory["present"]:
            raise GefsAerosolsError(
                f"{met} carries {', '.join(sorted(inventory['present']))} but not "
                f"{', '.join(sorted(wanted - inventory['present']))}; give an intermediate with all of "
                f"{', '.join(fields())} or none (WOOF then converts GEFS-Aerosols itself)")
        if inventory["native"] or not inventory["levels"]:
            raise GefsAerosolsError(
                f"{met} is not on isobaric levels (it carries {'a 3-D PRES' if inventory['native'] else 'no TT level'}"
                "); WOOF's GEFS-Aerosols conversion writes its fields on the intermediate's own pressure levels")
        if self.cycle is None:
            moments = [parse_time(t) for t in self.times] or [parse_time(when)]
            self.cycle = self._pinned(min(moments), max(moments)) or choose_cycle(
                min(moments), max(moments), exists=self.exists)
        lead0, lead1, weight = leads_for(self.cycle, parse_time(when))
        first, crop, files0 = self._lead(lead0)
        ratios = mixing_ratios(first, inventory["levels"])
        objects = sorted({item["url"] for item in files0.values()})
        if lead1 != lead0:
            second, crop1, files1 = self._lead(lead1)
            if crop1 != crop:
                raise GefsAerosolsError("two GEFS-Aerosols leads cropped to different grids")
            later = mixing_ratios(second, inventory["levels"])
            ratios = {name: (1.0 - weight) * ratios[name] + weight * later[name] for name in ratios}
            objects = sorted(set(objects) | {item["url"] for item in files1.values()})
        Path(self.work).mkdir(parents=True, exist_ok=True)
        out = Path(self.work) / when.replace(":", "") / met.name
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.resolve() == met.resolve():
            raise GefsAerosolsError(f"{met} is already in {self.work}; WOOF would overwrite its own input")
        append_records(met, out, ratios, inventory["levels"], crop, inventory, self.cycle)
        self.attached.append({
            "valid_time": when, "from": str(met), "from_sha256": _sha256(met), "path": str(out),
            "sha256": _sha256(out), "cycle": f"{self.cycle:%Y-%m-%dT%H}Z", "leads": sorted({lead0, lead1}),
            "lead_weight": round(weight, 6), "levels_pa": [float(v) for v in inventory["levels"]],
            "grid": {"south": crop.south, "west": crop.west, "nx": crop.nx, "ny": crop.ny, "dlat": 0.5, "dlon": 0.5},
            "objects": objects})
        return out

    def receipt(self) -> dict[str, Any]:
        return {"by": "WOOF's own conversion (woof.hex.gefs_aerosols), not the RRFS fork's (which ships no recipe) "
                      "and not NOAA's: GEFS-Aerosols ug/m3 on the 64 FV3 layers -> kg/kg on the intermediate's "
                      "isobaric levels (layer pressure from GEFS v12 L65 ak/bk and gec00 surface pressure; UPP's "
                      "moist density from gec00 temperature and humidity)",
                "table": str(TABLE.name), "table_sha256": table_sha256(),
                "cycle": f"{self.cycle:%Y-%m-%dT%H}Z" if self.cycle else None,
                "intermediates": list(self.attached)}
