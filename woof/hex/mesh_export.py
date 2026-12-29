"""``woof hex mesh-export``: write a hex mesh's cells as a SCRIP grid file or an ESMF unstructured mesh file.

    woof hex mesh-export --grid G.grid.nc [--scrip G.scrip.nc] [--esmf G.esmf.nc]
                         [--mask-field landmask [--mask-file G.static.nc]] [--clobber]

Regridding tools (ESMF_RegridWeightGen, esmpy, TempestRemap, NCO, CDO) read these two formats and not MPAS's own.
The cells are the grid's Voronoi polygons, global or limited-area, on a sphere of any radius:

* **SCRIP**: ``grid_center_lat/lon``, ``grid_corner_lat/lon`` (degrees), ``grid_area`` (radians^2) and ``grid_imask``.
  A cell with fewer corners than ``maxEdges`` repeats its last corner.
* **ESMF** (``gridType = "unstructured"``): shared ``nodeCoords``, 1-based ``elementConn`` filled with -1,
  ``numElementConn``, ``centerCoords``, ``elementArea`` (radians^2) and ``elementMask``.

Corners run counter-clockwise seen from outside, as both formats ask; a row stored clockwise is turned round.
``--mask-field`` sets the mask to 1 where a cell field of the grid (or of ``--mask-file``) is not zero; without it
every cell is 1.

Refused, because the file would be wrong without saying so: a planar mesh (it has no latitudes), a cell that names no
vertex, and a grid whose ``areaCell`` doesn't add up to the area of its own polygons on its ``sphere_radius`` (one is
in metres and the other on the unit sphere).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .errors import MpasPortError
from .netcdf_lock import NETCDF

#: Cells converted at a time, so that a mesh of tens of millions of cells never holds its corners in memory at once.
BLOCK = 1_000_000
#: How far the sum of areaCell may be from the sum of the polygons' own areas. A static file's binary32 fields and the
#: kite-sum areas MPAS stores agree far better; a wrong radius is wrong by 1e13.
AREA_TOLERANCE = 1.0e-3
#: How far apart (radians) one cell may be in the grid and in a mask file, whose positions may be binary32.
SAME_PLACE = 2.0e-6
#: The largest variable the classic 64-bit-offset format holds.
CLASSIC_LIMIT = 2 ** 32 - 4


class MeshExportRefusal(MpasPortError):
    """A mesh that cannot be written in the format asked, with the reason."""


def _unit(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def _triangles(centre: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Signed solid angle of every cell's fan of triangles (centre, corner k, corner k + 1): positive when the corners
    run counter-clockwise seen from outside. A repeated corner gives zero."""
    a = centre[:, None, :]
    b, c = corners, np.roll(corners, -1, axis=1)
    # From differences to the centre: the triple product of three nearly equal unit vectors loses a small cell's digits.
    triple = np.sum(a * np.cross(b - a, c - a), axis=-1)
    return 2.0 * np.arctan2(triple, 1.0 + np.sum(a * b, -1) + np.sum(b * c, -1) + np.sum(c * a, -1))


def corner_rows(vertices_on_cell: np.ndarray, n_edges_on_cell: np.ndarray) -> np.ndarray:
    """0-based corner indices, one row a cell, the last corner repeated to the full width."""
    width = vertices_on_cell.shape[1]
    count = n_edges_on_cell.astype(np.int64)
    if count.size and (count.min() < 3 or count.max() > width):
        raise MeshExportRefusal(f"nEdgesOnCell runs from {count.min()} to {count.max()}; a cell has 3 to {width} corners")
    slot = np.minimum(np.arange(width)[None, :], count[:, None] - 1)
    rows = np.take_along_axis(vertices_on_cell.astype(np.int64), slot, axis=1)
    if rows.size and rows.min() < 1:
        raise MeshExportRefusal("a cell names no vertex in one of its corners (verticesOnCell is 0 there), so its "
                                "polygon isn't closed; export the grid the cut was made from, or cut it again")
    return rows - 1


def counter_clockwise(rows: np.ndarray, count: np.ndarray, clockwise: np.ndarray) -> np.ndarray:
    """``rows`` with the corners of the ``clockwise`` cells in the opposite order, padding still last."""
    if not clockwise.any():
        return rows
    width = rows.shape[1]
    back = np.maximum(count[:, None].astype(np.int64) - 1 - np.arange(width)[None, :], 0)
    return np.where(clockwise[:, None], np.take_along_axis(rows, back, axis=1), rows)


def _mask(grid: Any, path: Path, field: str | None, mask_file: Path | None, n_cells: int) -> np.ndarray | None:
    from netCDF4 import Dataset
    if field is None:
        if mask_file is not None:
            raise MeshExportRefusal("--mask-file needs --mask-field, the name of the field that sets the mask")
        return None
    source = grid if mask_file is None else Dataset(mask_file)
    try:
        name = str(mask_file or path)
        if field not in source.variables:
            raise MeshExportRefusal(f"{name} has no field {field}")
        values = np.ma.filled(source[field][:], 0)
        if values.ndim == 2 and values.shape[0] == 1:
            values = values[0]
        if values.shape != (n_cells,):
            raise MeshExportRefusal(f"{field} of {name} has shape {values.shape}; a mask has one value for each of the "
                                    f"grid's {n_cells} cells")
        if source is not grid and {"latCell", "lonCell"} <= set(source.variables):
            place = [_unit(*(np.asarray(f[n][:], np.float64) for n in ("latCell", "lonCell"))) for f in (grid, source)]
            if place[0].shape != place[1].shape or np.abs(place[0] - place[1]).max(initial=0.0) > SAME_PLACE:
                raise MeshExportRefusal(f"the cells of {name} are not where the grid's are; its {field} belongs to "
                                        "another mesh, or to this one in another cell order")
        return (values != 0).astype(np.int32)
    finally:
        if source is not grid:
            source.close()


def _create(path: Path, clobber: bool, largest: int) -> Any:
    from netCDF4 import Dataset
    if path.is_dir():
        raise MeshExportRefusal(f"{path} is a folder; name a file")
    if path.exists() and not clobber:
        raise MeshExportRefusal(f"{path} already exists; pass --clobber to replace it")
    file = Dataset(_partial(path), "w", format="NETCDF3_64BIT_OFFSET" if largest <= CLASSIC_LIMIT else "NETCDF4")
    file.set_fill_off()
    return file


def _partial(path: Path) -> Path:
    """Where ``path`` is written until every output is complete, so a failure leaves an older file as it was."""
    return path.with_name(f"{path.name}.{os.getpid()}.partial")


def _variable(file: Any, name: str, kind: str, dims: tuple[str, ...], fill: Any = None, **attributes: str) -> Any:
    made = file.createVariable(name, kind, dims, **({} if fill is None else {"fill_value": fill}))
    made.setncatts(attributes)
    return made


def export_mesh(grid_path: Path, *, scrip: Path | None = None, esmf: Path | None = None, mask_field: str | None = None,
                mask_file: Path | None = None, clobber: bool = False, block: int = BLOCK) -> dict[str, Any]:
    """Write ``grid_path``'s cells to ``scrip`` and/or ``esmf``; returns the counts and the areas checked."""
    from netCDF4 import Dataset
    if scrip is None and esmf is None:
        raise MeshExportRefusal("nothing to write: give --scrip, --esmf or both")
    outputs = [Path(p).expanduser().absolute() for p in (scrip, esmf) if p is not None]
    inputs = [Path(p).expanduser().absolute() for p in (grid_path, mask_file) if p is not None]
    if len({p.resolve() for p in (*outputs, *inputs)}) != len(outputs) + len({p.resolve() for p in inputs}):
        raise MeshExportRefusal("each output needs a path of its own, different from the grid and the mask file")
    made: list[tuple[Path, Any]] = []
    with NETCDF, Dataset(grid_path) as grid:
        grid.set_auto_mask(False)
        try:
            receipt = _export(grid, Path(grid_path), scrip and Path(scrip), esmf and Path(esmf), mask_field, mask_file,
                              clobber, block, made)
            for _, file in made:
                file.close()                                    # the last data are written here, and may not fit
            for path, _ in made:
                os.replace(_partial(path), path)
            return receipt
        except BaseException:
            for _, file in made:
                try:
                    if file.isopen():
                        file.close()
                except (OSError, RuntimeError):
                    pass                                        # the first error is the one to report
            for path in outputs:                                # also one that could not be opened
                _partial(path).unlink(missing_ok=True)
            raise


def _export(grid, grid_path, scrip, esmf, mask_field, mask_file, clobber, block, made) -> dict[str, Any]:
    needed = ("latCell", "lonCell", "latVertex", "lonVertex", "verticesOnCell", "nEdgesOnCell", "areaCell")
    missing = [name for name in needed if name not in grid.variables]
    if missing:
        raise MeshExportRefusal(f"{grid_path} has no {', '.join(missing)}; give the mesh's grid or static file")
    if str(getattr(grid, "on_a_sphere", "YES")).strip().upper() not in ("YES", "Y", "T", "TRUE"):
        raise MeshExportRefusal(f"{grid_path} is a planar mesh; its cells have no latitude and longitude to export")
    radius = float(getattr(grid, "sphere_radius", 0.0))
    if not (radius > 0.0 and math.isfinite(radius)):
        raise MeshExportRefusal(f"{grid_path} declares no sphere_radius, so its areas can't be turned into radians^2")
    n_cells, width = grid["verticesOnCell"].shape
    lat_v = np.asarray(grid["latVertex"][:], np.float64)
    lon_v = np.asarray(grid["lonVertex"][:], np.float64)
    mask = _mask(grid, grid_path, mask_field, mask_file, n_cells)
    title = grid_path.name

    if scrip is not None:
        file = _create(scrip, clobber, n_cells * width * 8)
        made.append((scrip, file))
        file.setncatts({"title": title, "Conventions": "SCRIP"})
        for name, size in (("grid_size", n_cells), ("grid_corners", width), ("grid_rank", 1)):
            file.createDimension(name, size)
        _variable(file, "grid_dims", "i4", ("grid_rank",))[:] = n_cells
        s_centre = [_variable(file, f"grid_center_{a}", "f8", ("grid_size",), units="degrees") for a in ("lat", "lon")]
        s_mask = _variable(file, "grid_imask", "i4", ("grid_size",), units="unitless")
        s_area = _variable(file, "grid_area", "f8", ("grid_size",), units="radians^2")
        s_corner = [_variable(file, f"grid_corner_{a}", "f8", ("grid_size", "grid_corners"), units="degrees")
                    for a in ("lat", "lon")]
    if esmf is not None:
        file = _create(esmf, clobber, max(n_cells * width * 4, lat_v.size * 16))
        made.append((esmf, file))
        file.setncatts({"title": title, "gridType": "unstructured", "version": "0.9"})
        for name, size in (("nodeCount", lat_v.size), ("elementCount", n_cells), ("maxNodePElement", width),
                           ("coordDim", 2)):
            file.createDimension(name, size)
        nodes = _variable(file, "nodeCoords", "f8", ("nodeCount", "coordDim"), units="degrees")
        for start in range(0, lat_v.size, block):
            part = slice(start, start + block)
            nodes[part] = np.degrees(np.stack((lon_v[part], lat_v[part]), axis=-1))
        e_conn = _variable(file, "elementConn", "i4", ("elementCount", "maxNodePElement"), fill=np.int32(-1),
                           long_name="Node indices that define the element connectivity", start_index=np.int32(1))
        e_conn.set_auto_mask(False)
        e_count = _variable(file, "numElementConn", "i1", ("elementCount",), long_name="Number of nodes per element")
        e_centre = _variable(file, "centerCoords", "f8", ("elementCount", "coordDim"), units="degrees")
        e_area = _variable(file, "elementArea", "f8", ("elementCount",), units="radians^2")
        e_mask = _variable(file, "elementMask", "i4", ("elementCount",))

    area_sum = polygon_sum = 0.0
    turned = 0
    for start in range(0, n_cells, block):
        part = slice(start, min(start + block, n_cells))
        lat = np.asarray(grid["latCell"][part], np.float64)
        lon = np.asarray(grid["lonCell"][part], np.float64)
        area = np.asarray(grid["areaCell"][part], np.float64) / radius ** 2
        count = np.asarray(grid["nEdgesOnCell"][part])
        rows = corner_rows(np.asarray(grid["verticesOnCell"][part]), count)
        if rows.size and rows.max() >= lat_v.size:
            raise MeshExportRefusal(f"verticesOnCell names vertex {rows.max() + 1} of {lat_v.size}")
        angle = _triangles(_unit(lat, lon), _unit(lat_v[rows], lon_v[rows])).sum(axis=1)
        clockwise = angle < 0.0
        turned += int(clockwise.sum())
        rows = counter_clockwise(rows, count, clockwise)
        area_sum += float(area.sum())
        polygon_sum += float(np.abs(angle).sum())
        here = np.ones(len(lat), np.int32) if mask is None else mask[part]
        if scrip is not None:
            s_centre[0][part], s_centre[1][part] = np.degrees(lat), np.degrees(lon)
            s_corner[0][part], s_corner[1][part] = np.degrees(lat_v[rows]), np.degrees(lon_v[rows])
            s_area[part], s_mask[part] = area, here
        if esmf is not None:
            used = np.arange(width)[None, :] < count[:, None]
            e_conn[part] = np.where(used, rows + 1, -1).astype(np.int32)
            e_count[part] = count.astype(np.int8)
            e_centre[part] = np.degrees(np.stack((lon, lat), axis=-1))
            e_area[part], e_mask[part] = area, here
    if not abs(area_sum / polygon_sum - 1.0) <= AREA_TOLERANCE:
        raise MeshExportRefusal(
            f"the cells' areaCell adds up to {area_sum:.6g} radians^2 on the file's sphere_radius {radius:g}, and their "
            f"polygons cover {polygon_sum:.6g}; the areas and the radius aren't in the same units")
    return {"grid": str(grid_path), "cells": int(n_cells), "vertices": int(lat_v.size), "max_corners": int(width),
            "sphere_radius": radius, "area_radians2": area_sum, "polygon_area_radians2": polygon_sum,
            "fraction_of_sphere": area_sum / (4.0 * math.pi), "corners_reversed": turned,
            "masked_out": 0 if mask is None else int((mask == 0).sum()),
            "scrip": None if scrip is None else str(scrip), "esmf": None if esmf is None else str(esmf)}


def run_mesh_export(arguments: argparse.Namespace) -> int:
    receipt = export_mesh(arguments.grid, scrip=arguments.scrip, esmf=arguments.esmf, mask_field=arguments.mask_field,
                          mask_file=arguments.mask_file, clobber=arguments.clobber)
    print(json.dumps(receipt, indent=2))
    return 0


def add_mesh_export_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "mesh-export", help="write a mesh's cells as a SCRIP or ESMF file for regridding tools",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=Path, required=True, help="the MPAS grid or static file, global or limited-area")
    parser.add_argument("--scrip", type=Path, default=None, help="write a SCRIP grid file here")
    parser.add_argument("--esmf", type=Path, default=None, help="write an ESMF unstructured mesh file here")
    parser.add_argument("--mask-field", default=None, metavar="NAME",
                        help="cell field that sets the mask: 1 where it is not zero (default: every cell 1)")
    parser.add_argument("--mask-file", type=Path, default=None, help="the file that holds --mask-field (default: --grid)")
    parser.add_argument("--clobber", action="store_true", help="replace files that already exist")
    parser.set_defaults(handler=run_mesh_export)
