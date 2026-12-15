"""Annual inventories read from files the user downloads (CAMS-REG-ANT).

Some inventories cannot be fetched by WOOF: CAMS-REG-ANT, the Copernicus
European regional anthropogenic inventory, is served by ECCAD
(https://eccad.sedoo.fr) behind a personal login with no download API.  The
user downloads the yearly NetCDF files and places them in the emission
cache, the directory every other chemistry emission input is prepared in
(``$WOOF_CHEM_SOURCE_CACHE`` or ``~/.woof/chem-sources``, one
sub-directory per source: :func:`woof.chem_emission_frames.source_cache_dir`),
here ``<cache>/cams-reg-ant/``.  Nothing is downloaded and no credential is
read; a missing file is refused by name with what to download and where.

The source row (``grid.kind == "user_regular_latlon"``) declares per field:

* ``selector.file_tokens``: the species tokens a file name may carry (ECCAD
  names files by species: ``nox``, ``pm2_5``, ...), matched case-blind as a
  whole token between ``_ - .`` separators;
* ``selector.variables``: the NetCDF variables tried in order (ECCAD's
  sector total ``sum``);
* or ``absent: true`` for a field the inventory does not carry (CAMS-REG has
  no gridded BC or OC); the field is zero, so the speciations put the whole
  PM2.5 into their unspeciated rows and no mass is lost.

A file's year is the 4-digit year token in its name; the inventory year is
the newest year EVERY present field has, so a run never mixes years.  Two
files of one field and year are refused (which is which cannot be told).

The grid is read from the file and checked regular (the row's spacing,
within 1e-4 degree), south to north (a north-to-south file is flipped) and
inside the row's declared domain.  Units must be kg m-2 s-1; a missing,
non-finite or negative value is refused by name, as for EDGAR.

NOx.  ECCAD states that it converted CAMS-REG's NOx from NO2-equivalent mass
to NO mass.  WOOF's speciations read NOx as NO2-equivalent mass (EDGAR's
convention), so a NOx field is scaled by 46.0055/30.0061 when the file says
NO: by the variable's ``molecular_weight`` attribute when it has one (30 or
46 g/mol, within 1), else by the row's ``nox_mass_as``.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["USER_GRID", "UserInventoryError", "is_user_inventory",
           "serves_user_source", "resolve_files", "decode_user_file",
           "check_present"]

USER_GRID = "user_regular_latlon"

#: g/mol: NOx as NO2-equivalent mass and as NO mass.
MOLAR_NO2 = 46.0055
MOLAR_NO = 30.0061

_UNITS = {"kgm-2s-1", "kg/m2/s", "kgm**-2s**-1", "kg/m^2/s", "kgm^-2s^-1"}
_YEAR = re.compile(r"(?<![0-9])((?:19|20)[0-9]{2})(?![0-9])")


class UserInventoryError(ValueError):
    """A user-supplied inventory file is missing or unusable; the message
    names the file, the field and what to do."""


def is_user_inventory(source) -> bool:
    return (source.grid or {}).get("kind") == USER_GRID


def serves_user_source(source) -> bool:
    """Is ``source`` a user-file inventory row this module can read?"""
    if source.kind != "emission" or source.format != "netcdf":
        return False
    if source.remap != "bilinear" or not is_user_inventory(source):
        return False
    for spec in source.variables.values():
        if spec.get("units") != "kg m-2 s-1":
            return False
        if spec.get("absent") is True:
            continue
        selector = spec.get("selector") or {}
        if not selector.get("file_tokens") or not selector.get("variables"):
            return False
    return True


def _present_fields(source) -> list[str]:
    return sorted(f for f, spec in source.variables.items()
                  if spec.get("absent") is not True)


def _tokens(name: str) -> set[str]:
    stem = name[:-3] if name.lower().endswith(".nc") else name
    return {t for t in re.split(r"[_.\-]+", stem.lower()) if t}


def _matches(name: str, tokens) -> bool:
    lowered = name.lower()
    words = _tokens(name)
    for token in tokens:
        token = token.lower()
        if "_" in token or "." in token or "-" in token:
            # A token with a separator (pm2_5) is matched between separators.
            if re.search(r"(^|[_.\-])" + re.escape(token) + r"([_.\-]|$)",
                         lowered[:-3] if lowered.endswith(".nc") else lowered):
                return True
        elif token in words:
            return True
    return False


def _remedy(source, directory: Path) -> str:
    grid = source.grid
    return (f"Download the yearly NetCDF files of {source.name} "
            f"({grid.get('download_page', 'the provider')}, a free account "
            f"is needed) for the fields {', '.join(_present_fields(source))} "
            f"and place them in {directory} (the emission cache: "
            "$WOOF_CHEM_SOURCE_CACHE or ~/.woof/chem-sources); or run the "
            "default inventory, chem_sources = \"edgar-v81\".")


@dataclass(frozen=True)
class Resolved:
    year: int
    files: dict  # field -> Path


def resolve_files(source, directory) -> Resolved:
    """``Resolved(year, {field: path})`` for every present field of
    ``source`` in ``directory``; refused by name when a field has no file,
    when no year is common to all fields, or when two files of one field
    share the inventory year."""
    directory = Path(directory)
    names = (sorted(p.name for p in directory.iterdir()
                    if p.is_file() and p.name.lower().endswith(".nc"))
             if directory.is_dir() else [])
    if not names:
        raise UserInventoryError(
            f"{source.name}: no NetCDF files in {directory}.  " + _remedy(source, directory))
    by_field: dict[str, dict[int, list[str]]] = {}
    missing = []
    for field in _present_fields(source):
        tokens = source.variables[field]["selector"]["file_tokens"]
        years: dict[int, list[str]] = {}
        for name in names:
            if not _matches(name, tokens):
                continue
            found = _YEAR.findall(name)
            if len(set(found)) != 1:
                raise UserInventoryError(
                    f"{source.name}/{field}: {directory / name} names "
                    f"{'no' if not found else 'more than one'} year "
                    f"({sorted(set(found))}); the inventory year is read from "
                    "the file name (one 4-digit year), so rename it")
            years.setdefault(int(found[0]), []).append(name)
        if not years:
            missing.append(f"{field} (a file name holding one of "
                           f"{', '.join(tokens)})")
        by_field[field] = years
    if missing:
        raise UserInventoryError(
            f"{source.name}: {directory} has no file for "
            f"{'; '.join(missing)}.  " + _remedy(source, directory))
    common = set.intersection(*(set(y) for y in by_field.values()))
    if not common:
        held = {f: sorted(y) for f, y in by_field.items()}
        raise UserInventoryError(
            f"{source.name}: no year is present for every field in {directory} "
            f"(years per field: {held}); download one year for all fields")
    year = max(common)
    files = {}
    for field, years in by_field.items():
        chosen = years[year]
        if len(chosen) > 1:
            raise UserInventoryError(
                f"{source.name}/{field}: {len(chosen)} files for {year} in "
                f"{directory} ({', '.join(chosen)}); which one is meant cannot "
                "be told, so keep one")
        files[field] = directory / chosen[0]
    return Resolved(year, files)


def check_present(source, directory) -> Resolved:
    """The early refusal a run makes at init (no file is read)."""
    return resolve_files(source, directory)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _coordinate(dataset, names, what, source, field, path):
    for name in names:
        if name in dataset.variables:
            return np.asarray(dataset.variables[name][:], dtype=np.float64)
    raise UserInventoryError(
        f"{source.name}/{field}: {path.name} has no {what} coordinate "
        f"(looked for {', '.join(names)})")


def _regular(values, step, what, source, field, path):
    if values.ndim != 1 or values.size < 2:
        raise UserInventoryError(
            f"{source.name}/{field}: {path.name}'s {what} is not a 1-D axis")
    diffs = np.diff(values)
    if not (np.all(diffs > 0.0) or np.all(diffs < 0.0)):
        raise UserInventoryError(
            f"{source.name}/{field}: {path.name}'s {what} changes direction; "
            "a regular axis runs one way")
    if np.max(np.abs(np.abs(diffs) - step)) > 1e-4:
        raise UserInventoryError(
            f"{source.name}/{field}: {path.name}'s {what} is not the row's "
            f"regular {step} degree spacing (steps {float(np.min(np.abs(diffs))):.6g}"
            f"..{float(np.max(np.abs(diffs))):.6g})")


_LAT_DIMS = ("lat", "latitude", "y")
_LON_DIMS = ("lon", "longitude", "x")
#: A sub-annual file name: a month word, or a year followed by a month.
_SUBANNUAL = re.compile(
    r"(^|[_.\-])(month|monthly|mon|daily|day|hourly)([_.\-]|$)"
    r"|(?<![0-9])(19|20)[0-9]{2}([_.\-]?)(0[1-9]|1[0-2])(?![0-9])", re.I)


def _period_days(dataset):
    """The span in days of the time axis's bounds, or None when the file
    declares no time bounds."""
    import netCDF4

    if "time" not in dataset.variables:
        return None
    time = dataset.variables["time"]
    bounds = getattr(time, "bounds", None)
    if not bounds or bounds not in dataset.variables:
        return None
    edges = np.asarray(dataset.variables[bounds][:], dtype=np.float64).reshape(-1)
    units = getattr(time, "units", "")
    calendar = getattr(time, "calendar", "standard")
    try:
        first, last = netCDF4.num2date([edges.min(), edges.max()], units, calendar)
    except Exception:
        return None
    return (last - first).total_seconds() / 86400.0


def decode_user_file(source, field: str, path) -> tuple[np.ndarray, dict, dict]:
    """``(values, grid, facts)``: the (nlat, nlon) float64 flux density of
    ``field`` south to north in kg m-2 s-1 (NOx as NO2-equivalent mass), the
    grid it lies on (a ``regular_latlon`` mapping
    :func:`woof.chem_inventory_frames.bilinear` reads), and what the receipt
    records (variable, NOx mass basis and scale, and the sha256 and size of
    the very bytes decoded: the file is read once into memory)."""
    import netCDF4

    path = Path(path)
    if _SUBANNUAL.search(path.name[:-3] if path.name.lower().endswith(".nc") else path.name):
        raise UserInventoryError(
            f"{source.name}/{field}: {path.name} names a month or a sub-annual "
            "period; the yearly file is read (its mean is the annual mean the "
            "temporal profiles scale), so download the yearly product")
    raw = path.read_bytes()
    snapshot = {"file_sha256": hashlib.sha256(raw).hexdigest(),
                "file_bytes": len(raw)}
    spec = source.variables[field]
    selector = spec["selector"]
    row_grid = source.grid
    step_lat = float(row_grid["spacing_lat_deg"])
    step_lon = float(row_grid["spacing_lon_deg"])
    with netCDF4.Dataset(path.name, mode="r", memory=raw) as dataset:
        span = _period_days(dataset)
        if span is not None and span < 360.0:
            raise UserInventoryError(
                f"{source.name}/{field}: {path.name}'s time bounds span "
                f"{span:.1f} days; the yearly file (a year's mean) is read")
        name = next((v for v in selector["variables"] if v in dataset.variables), None)
        if name is None:
            raise UserInventoryError(
                f"{source.name}/{field}: {path.name} has none of the variables "
                f"{selector['variables']} (it has {sorted(dataset.variables)[:12]})")
        variable = dataset.variables[name]
        variable.set_auto_maskandscale(True)
        units = str(getattr(variable, "units", ""))
        if units.replace(" ", "") not in _UNITS:
            raise UserInventoryError(
                f"{source.name}/{field}: {path.name}:{name} is in {units!r}, not "
                "kg m-2 s-1 (ECCAD's unit); a file in another unit (TNO's "
                "native kg per cell per year) is not read")
        molecular = getattr(variable, "molecular_weight", None)
        dims = tuple(d.lower() for d in variable.dimensions)
        data = variable[:]
        lat = _coordinate(dataset, ("lat", "latitude"), "latitude", source, field, path)
        lon = _coordinate(dataset, ("lon", "longitude"), "longitude", source, field, path)
    masked = int(np.ma.count_masked(data))
    if masked:
        raise UserInventoryError(
            f"{source.name}/{field}: {masked} values in {path.name}:{name} are "
            "the file's fill or missing value; a missing flux is not a flux")
    values = np.asarray(np.ma.getdata(data), dtype=np.float64)
    while values.ndim > 2 and values.shape[0] == 1:
        values = values[0]
        dims = dims[1:]
    if len(dims) == 2:
        if dims[0] in _LON_DIMS and dims[1] in _LAT_DIMS:
            values, dims = values.T, (dims[1], dims[0])
        if not (dims[0] in _LAT_DIMS and dims[1] in _LON_DIMS):
            raise UserInventoryError(
                f"{source.name}/{field}: {path.name}:{name} is laid out as "
                f"{dims}; a (lat, lon) field is read")
    if values.ndim != 2:
        raise UserInventoryError(
            f"{source.name}/{field}: {path.name}:{name} has shape {values.shape}; "
            "a yearly file (one time step of lat x lon) is read, not a "
            "monthly or sector-stacked one")
    if values.shape != (lat.size, lon.size):
        raise UserInventoryError(
            f"{source.name}/{field}: {path.name}:{name} is {values.shape}, its "
            f"lat/lon axes are ({lat.size}, {lon.size}); a (lat, lon) field is read")
    _regular(lat, step_lat, "latitude", source, field, path)
    _regular(lon, step_lon, "longitude", source, field, path)
    if lat[1] < lat[0]:
        lat, values = lat[::-1], values[::-1, :]
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    if np.any(np.diff(lon) <= 0.0):
        order = np.argsort(lon)
        lon, values = lon[order], values[:, order]
        _regular(lon, step_lon, "longitude", source, field, path)
    domain = row_grid["domain"]
    tol = max(step_lat, step_lon)
    if (lat[0] < domain["lat_south"] - tol or lat[-1] > domain["lat_north"] + tol
            or lon[0] < domain["lon_west"] - tol or lon[-1] > domain["lon_east"] + tol):
        raise UserInventoryError(
            f"{source.name}/{field}: {path.name} spans {lat[0]:.3f}..{lat[-1]:.3f} N, "
            f"{lon[0]:.3f}..{lon[-1]:.3f} E, beyond the row's domain "
            f"{domain}; is it the {source.name} file?")
    bad = int(np.count_nonzero(~np.isfinite(values)))
    if bad:
        raise UserInventoryError(
            f"{source.name}/{field}: {bad} non-finite values in {path.name}:{name}")
    if np.any(values < 0.0):
        raise UserInventoryError(
            f"{source.name}/{field}: negative flux densities in {path.name}:{name}")
    facts = {"variable": name, **snapshot}
    basis = spec.get("nox_mass_as")
    if basis is not None:
        if molecular is not None:
            weight = float(np.asarray(molecular).reshape(-1)[0])
            if abs(weight - MOLAR_NO) <= 1.0:
                basis, how = "NO", "molecular_weight attribute"
            elif abs(weight - MOLAR_NO2) <= 1.0:
                basis, how = "NO2", "molecular_weight attribute"
            else:
                raise UserInventoryError(
                    f"{source.name}/{field}: {path.name}:{name} declares "
                    f"molecular_weight {weight}, neither NO ({MOLAR_NO}) nor "
                    f"NO2 ({MOLAR_NO2}); its NOx mass basis cannot be told")
        else:
            how = "row nox_mass_as (ECCAD's documented conversion)"
        scale = MOLAR_NO2 / MOLAR_NO if basis == "NO" else 1.0
        values = values * scale
        facts.update(nox_mass_as=basis, nox_basis_from=how, scale=scale)
    # The file's own mean spacing, so the cell centres do not drift.
    grid = {"kind": "regular_latlon", "global": False,
            "spacing_lat_deg": float(lat[-1] - lat[0]) / (lat.size - 1),
            "spacing_lon_deg": float(lon[-1] - lon[0]) / (lon.size - 1),
            "lat_first": float(lat[0]), "lon_first": float(lon[0]),
            "nlat": int(lat.size), "nlon": int(lon.size)}
    return values, grid, facts
