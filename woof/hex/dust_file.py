# SPDX-License-Identifier: Apache-2.0
"""``woof hex dust-file``: the soil file NOAA's smoke and dust scheme needs to raise dust, for any mesh.

The scheme's dust half (FENGSHA; MPAS-Model-rrfs 44c0849, SMOKE 5d2c71e2 dust_fengsha_mod.F90) reads five fields once, at
the start, from its ``dust_input`` stream: ``sandfrac_in``, ``clayfrac_in`` (mass fractions), ``uthres_in`` (dry threshold
friction velocity, m s-1), ``ssm_in`` (sediment supply, 0 to 1) and ``rdrag_m_in`` (drag partition, twelve months). NOAA
publishes them on a 0.1 degree grid; its own tool for making the mesh file (rrfs-workflow chem_prep_dust.sh) interpolates
between the four nearest points. This command averages over each cell instead.

What is averaged how. The flux is proportional to the sediment supply (``ssm ** dust_gamma``, gamma 1 in NOAA's setting):

* ``ssm_in`` is the mean over the whole cell, water and bare rock counting as zero, so supply times area is kept: that is
  the total this command checks against the source. Boxes without sand, clay or a threshold cannot raise dust in the
  scheme and count as zero on both sides; the receipt gives their supply (``supply_without_soil``);
* the four others are means over the boxes that have supply, weighted by it, because the soil of a box that gives no dust
  says nothing about the dust of the cell. The source marks such boxes with a threshold of 999 m s-1; a plain mean, or
  interpolation, mixes that mark in and turns off every cell at the edge of a desert.

A cell without supply gets zeros and the source's own 999 m s-1: the scheme raises no dust there.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

import numpy as np

TABLE = Path(__file__).with_name("data") / "smoke-inputs.v1.json"
DEFAULT = "fengsha-2022"
#: What the published files call each field and the coordinates.
NAMES = {"sand": ("sandfrac",), "clay": ("clayfrac",), "uthres": ("uthres",), "supply": ("sep", "ssm"),
         "drag": ("albedo_drag", "rdrag"), "latitude": ("lat", "latitude"), "longitude": ("lon", "longitude")}
#: A threshold at or above this (m s-1) is the source's mark for "no dust here", not a wind.
NO_DUST_UTHRES = 10.0
MARK = 999.0
#: The dust settings of NOAA's RRFS workflow (parm/chemistry/namelist.atmosphere), for the line the command prints.
SETTINGS = {"config_dust_scheme": "'on'", "num_chem": "2", "dust_alpha": "1.0", "dust_gamma": "1.0",
            "dust_drylimit_factor": "0.1", "dust_moist_correction": "0.1", "drydep_opt": "1", "pm_settling": "1",
            "wetdep_ls_opt": "1", "wetdep_ls_alpha": "0.5"}


def source_row(name: str = DEFAULT) -> dict:
    rows = json.loads(TABLE.read_text())["dust"]
    if name not in rows:
        raise ValueError(f"no dust source {name!r}; there are: {', '.join(rows)}")
    return {"name": name, **rows[name]}


def describe(row: dict) -> str:
    return (f"{row['title']}\n  download: {row['bytes'] / 1e6:.0f} MB, once, from {row['urls'][0]}\n"
            f"  terms: {row['terms']} ({row['terms_url']})")


def _digest(path: Path) -> str:
    held = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            held.update(block)
    return held.hexdigest()


def fetch(row: dict, *, cache=None, opener=None) -> Path:
    """The source file in the cache, moved once; a file whose digest is not the table's is never used."""
    from .assets import hex_cache_root
    from .net_retry import copy_url
    folder = Path(cache) if cache is not None else hex_cache_root() / "smoke-inputs"
    path = folder / row["file"]
    if path.is_file():
        if _digest(path) == row["sha256"]:
            return path
        raise ValueError(f"{path} is not the published file (its digest differs); remove it to fetch it again")
    folder.mkdir(parents=True, exist_ok=True)
    part, problems = path.with_name(f"{path.name}.{os.getpid()}.part"), []
    try:
        for url in row["urls"]:
            try:
                copy_url(url, part, timeout=90, opener=opener)
            except OSError as error:
                problems.append(f"{url}: {error}")
                continue
            if _digest(part) == row["sha256"]:
                os.replace(part, path)
                return path
            problems.append(f"{url}: the file there is another one now (its digest differs)")
    finally:
        part.unlink(missing_ok=True)
    raise ValueError(f"could not fetch {row['file']}: " + "; ".join(problems))


def read_source(path) -> dict:
    """The five fields as float32 on increasing coordinates, missing values as NaN, and their grid."""
    import netCDF4
    from .cell_overlap import SourceGrid
    from .netcdf_lock import NETCDF
    held = {}
    with NETCDF, netCDF4.Dataset(str(path)) as data:
        for key, names in NAMES.items():
            name = next((n for n in names if n in data.variables), None)
            if name is None:
                raise ValueError(f"{Path(path).name} has no {' or '.join(names)}: it is not a FENGSHA dust input file")
            values = np.ma.filled(np.ma.asarray(data.variables[name][:], np.float64 if key.endswith("tude") else np.float32),
                                  np.nan)
            held[key] = values
        month = data.variables[NAMES["drag"][0] if NAMES["drag"][0] in data.variables else NAMES["drag"][1]].dimensions[0]
        clock = data.variables.get(month)
        if clock is not None and "since" in getattr(clock, "units", ""):
            stamps = netCDF4.num2date(clock[:], clock.units, getattr(clock, "calendar", "standard"))
            if [s.month for s in np.ravel(stamps)] != list(range(1, 13)):
                raise ValueError(f"{Path(path).name}: the drag partition is not one field for each month, January first")
    latitude, longitude = held.pop("latitude"), held.pop("longitude")
    if latitude.ndim != 1 or longitude.ndim != 1:
        raise ValueError(f"{Path(path).name}: only a regular latitude/longitude grid can be averaged over the cells")
    if latitude[0] > latitude[-1]:
        latitude = latitude[::-1]
        held = {key: values[..., ::-1, :] for key, values in held.items()}
    held["grid"] = SourceGrid.from_centres(latitude, longitude)
    shape = held["grid"].shape
    for key in ("sand", "clay", "uthres", "supply", "drag"):
        want = (12, *shape) if key == "drag" else shape
        if held[key].shape != want:
            raise ValueError(f"{Path(path).name}: {key} is {held[key].shape}, not {want}")
    return held


def on_cells(source: dict, remap) -> tuple[dict, dict]:
    """The scheme's five fields on the mesh's cells, and what the check of the totals found."""
    usable = (np.isfinite(source["sand"]) & np.isfinite(source["clay"]) & (source["uthres"] < NO_DUST_UTHRES))
    supply = np.where(usable & (source["supply"] > 0), source["supply"], 0.0).astype(np.float64)
    without_soil = np.where(usable, 0.0, np.nan_to_num(source["supply"])).astype(np.float64)
    ssm, _ = remap.mean(supply)
    ssm = np.where(remap.covered > 0, ssm * remap.covered, 0.0)          # what the source does not cover gives nothing
    made = {"ssm_in": ssm}
    gives = ssm > 0
    for name, key, empty in (("sandfrac_in", "sand", 0.0), ("clayfrac_in", "clay", 0.0), ("uthres_in", "uthres", MARK)):
        made[name] = np.where(gives, remap.mean(source[key], supply)[0], empty)
    drag = np.empty((remap.cells, 12))
    for month in range(12):
        field = source["drag"][month]
        known = np.where(np.isfinite(field), supply, 0.0)
        drag[:, month] = np.where(gives, np.nan_to_num(remap.mean(field, known)[0]), 0.0)
    made["rdrag_m_in"] = drag
    made = {name: values.astype(np.float32) for name, values in made.items()}
    totals = remap.totals(supply)
    totals["written"] = float(np.sum(made["ssm_in"].astype(np.float64) * remap.outline_area)) * remap.radius_m ** 2
    totals["difference"] = abs(totals["written"] - totals["on_the_cells"]) / max(totals["on_the_cells"], 1e-300)
    totals["supply_without_soil"] = float(np.sum(without_soil * remap.grid.box_area())) * remap.radius_m ** 2
    return made, totals


#: Largest relative difference between the supply written and the supply of the source that is let through.
TOLERANCE = 1e-6
UNITS = {"sandfrac_in": "1", "clayfrac_in": "1", "uthres_in": "m s-1", "ssm_in": "1", "rdrag_m_in": "1"}


def make(mesh, output, *, source_file, row=None, overwrite=False) -> dict:
    """Write the dust file of ``mesh`` and return its receipt."""
    import netCDF4
    from .cell_overlap import Overlap, mesh_polygons
    from .netcdf_lock import NETCDF
    mesh, output, source_file = Path(mesh), Path(output), Path(source_file)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists; --overwrite replaces it")
    if output.exists() and output.resolve() in (mesh.resolve(), source_file.resolve()):
        raise ValueError(f"{output} is an input of this command")
    source = read_source(source_file)
    polygons = mesh_polygons(mesh)
    remap = Overlap(source["grid"], polygons)
    made, totals = on_cells(source, remap)
    whole_sphere = bool(abs(np.sum(remap.outline_area) / (4.0 * np.pi) - 1.0) < 1e-6)
    checks = {"supply_area_m2": totals, "mesh_is_global": whole_sphere,
              "cell_area_largest_difference": float(np.max(np.abs(
                  remap.outline_area * remap.radius_m ** 2 / remap.cell_area_m2 - 1.0)))}
    reference = totals["source_whole_grid"] if whole_sphere and source["grid"].periodic else totals["on_the_cells"]
    away = abs(totals["written"] - reference) / max(reference, 1e-300)
    # A region has no total of its own to meet. Under a global source each of its cells must be covered exactly once.
    grid = source["grid"]
    if grid.periodic and abs(np.sum(grid.box_area()) / (4.0 * np.pi) - 1.0) < 1e-9:
        away = max(away, float(np.max(np.abs(remap.covered - 1.0))))
    if away > TOLERANCE or totals["largest_share_of_a_box"] > 1.0 + 1e-6:
        raise ValueError(f"the supply on the cells differs from the source's by {away:.2g} (limit {TOLERANCE:g}) and a box "
                         f"was shared out {totals['largest_share_of_a_box']:.6f} times: the mesh's cells do not tile")
    bad = [name for name, values in made.items() if not np.isfinite(values).all()]
    if bad:
        raise ValueError(f"missing values left in {', '.join(bad)}")
    receipt = {"schema": "woof-hex.dust-file/v1", "mesh": str(mesh), "cells": remap.cells, "source": str(source_file),
               "source_sha256": row["sha256"] if row else _digest(source_file), "source_name": row["name"] if row else None,
               "terms": row and f"{row['terms']} ({row['terms_url']})",
               "cells_with_supply": int((made["ssm_in"] > 0).sum()),
               "cells_partly_outside_the_source": int((remap.covered < 1.0 - 1e-6).sum()), "checks": checks,
               "ranges": {name: [float(values.min()), float(values.max())] for name, values in made.items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(f"{output.name}.{os.getpid()}.part")
    try:
        with NETCDF, netCDF4.Dataset(str(part), "w", format="NETCDF3_64BIT_OFFSET") as data:
            data.createDimension("nCells", remap.cells)
            data.createDimension("nMonths", 12)
            for name, values in made.items():
                held = data.createVariable(name, "f4", ("nCells", "nMonths")[:values.ndim])
                held.units = UNITS[name]
                held[:] = values
            data.title = "Dust inputs on the cells of an MPAS mesh, made by woof hex dust-file; not a NOAA product"
            data.source = (f"{row['title']}, averaged over the cells" if row else source_file.name)
        os.replace(part, output)
    finally:
        part.unlink(missing_ok=True)
    output.with_name(output.name + ".json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def run_line(output) -> str:
    options = " ".join(f'--physics "{key}={value}"' if "\'" in value else f"--physics {key}={value}" for key, value in SETTINGS.items())
    return f"--physics-suite hrrrv5 --stream-input {shlex.quote(f'dust_input={output}')} {options}"


def main(arguments) -> int:
    row = None if arguments.input else source_row(arguments.source)
    if row is not None:
        print(describe(row), file=sys.stderr, flush=True)
    if arguments.show:
        return 0
    if arguments.mesh is None or arguments.output is None:
        raise ValueError("dust-file needs --mesh and --output (or --show, which only prints the source)")
    receipt = make(arguments.mesh, arguments.output, row=row, overwrite=arguments.overwrite,
                   source_file=arguments.input or fetch(row, cache=arguments.cache))
    held = receipt["checks"]["supply_area_m2"]
    print(f"{arguments.output}: dust can rise from {receipt['cells_with_supply']} of {receipt['cells']} cells; "
          f"sediment supply times area {held['written'] / 1e6:.6g} km2 on the cells, {held['source_whole_grid'] / 1e6:.6g} "
          "km2 in the source where it has soil and a threshold" + ("" if receipt["checks"]["mesh_is_global"] else " (the mesh is a region)"))
    print("woof hex forecast options: " + run_line(arguments.output))
    print("with --smoke as well: give num_chem=3")
    return 0


def add_parser(commands) -> None:
    parser = commands.add_parser("dust-file", help="make the soil file the smoke scheme needs to raise dust, for a mesh")
    parser.add_argument("--mesh", type=Path, help="the run's mesh, static or init file")
    parser.add_argument("--output", type=Path, metavar="FILE", help="the dust file to write, for example dust.init.nc")
    parser.add_argument("--source", default=DEFAULT, help=f"the published soil data to use (default {DEFAULT})")
    parser.add_argument("--input", type=Path, metavar="FILE", help="a FENGSHA input file of your own, in place of --source")
    parser.add_argument("--show", action="store_true", help="print the source, its download size and its terms, and stop")
    parser.add_argument("--cache", type=Path, metavar="DIR", help="where the download is kept (default: the hex cache)")
    parser.add_argument("--overwrite", action="store_true", help="replace the output file if it exists")
    parser.set_defaults(handler=main)


__all__ = ["add_parser", "fetch", "make", "on_cells", "read_source", "source_row"]
