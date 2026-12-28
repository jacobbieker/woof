# SPDX-License-Identifier: Apache-2.0
"""Latitude/longitude fields on hex cells, by the area each source box shares with each cell.

One set of weights serves any number of fields on the same source grid: :meth:`Overlap.integral` gives the amount in
each cell (a flux in kg m-2 s-1 becomes kg s-1), :meth:`Overlap.flux` that amount over the mesh's own cell area, and
:meth:`Overlap.mean` an area mean, with weights of its own if wanted. Everything is summed in float64.

How the area is found. A cell is the polygon of its vertices, drawn in the plane of longitude and sin(latitude). Area
there is area on the sphere, and a latitude/longitude box is an exact rectangle. The great-circle edges are cut into
short pieces and each piece is straight in that plane. Two neighbours cut their common edge at the same points, so the
cells tile the sphere with no gap and no overlap, and what lies inside the mesh is shared out completely. The area of
each box in each cell is then exact (the signed-area sums of a polygon rasteriser), whether the boxes are smaller or
larger than the cells.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The sphere of the MPAS-A meshes (constants.F: a = 6371229 m).
EARTH_RADIUS_M = 6371229.0
#: Pieces of each cell edge. The piece's sagitta falls with its square; near a pole the plane bends the edges most.
EDGE_PIECES = 8


@dataclass(frozen=True)
class SourceGrid:
    """Box edges of a regular or uneven latitude/longitude grid, both increasing, in degrees."""

    latitude_edges: np.ndarray
    longitude_edges: np.ndarray

    @classmethod
    def from_centres(cls, latitude, longitude) -> "SourceGrid":
        """The grid whose box edges lie halfway between increasing centres."""
        edges = []
        for name, values, limit in (("latitude", latitude, 90.0), ("longitude", longitude, None)):
            centres = np.asarray(values, dtype=np.float64)
            if centres.ndim != 1 or centres.size < 2 or not np.all(np.diff(centres) > 0):
                raise ValueError(f"the source's {name} must be one increasing row of at least two centres")
            middle = 0.5 * (centres[1:] + centres[:-1])
            made = np.concatenate(([centres[0] - (middle[0] - centres[0])], middle,
                                   [centres[-1] + (centres[-1] - middle[-1])]))
            edges.append(made if limit is None else np.clip(made, -limit, limit))
        return cls(*edges)

    def __post_init__(self):
        for name, values in (("latitude", self.latitude_edges), ("longitude", self.longitude_edges)):
            if np.ndim(values) != 1 or np.size(values) < 2 or not np.all(np.diff(values) > 0):
                raise ValueError(f"the source's {name} edges must increase")
        if np.ptp(self.longitude_edges) > 360.0 + 1e-6:
            raise ValueError("the source's longitudes cover more than one turn")

    @property
    def shape(self) -> tuple[int, int]:
        return self.latitude_edges.size - 1, self.longitude_edges.size - 1

    @property
    def periodic(self) -> bool:
        return abs(np.ptp(self.longitude_edges) - 360.0) < 1e-6

    def box_area(self) -> np.ndarray:
        """The area of the boxes of each row, on the unit sphere, for each column: (rows, columns)."""
        return np.diff(np.sin(np.radians(self.latitude_edges)))[:, None] * np.diff(np.radians(self.longitude_edges))


def mesh_polygons(mesh) -> dict:
    """The cells of an MPAS mesh file (grid, static or init): corner positions in radians, and areas in m2."""
    import netCDF4
    from .netcdf_lock import NETCDF
    with NETCDF, netCDF4.Dataset(str(mesh)) as data:
        lacking = [n for n in ("latVertex", "lonVertex", "verticesOnCell", "nEdgesOnCell", "areaCell")
                   if n not in data.variables]
        if lacking:
            raise ValueError(f"{Path(mesh).name} has no {', '.join(lacking)}: name the mesh, static or init file of the run")
        take = lambda name: np.ma.getdata(data.variables[name][:])  # noqa: E731
        radius = float(getattr(data, "sphere_radius", EARTH_RADIUS_M)) or EARTH_RADIUS_M
        area = np.asarray(take("areaCell"), np.float64)
        if radius < 1000.0:                       # a mesh file on the unit sphere
            area = area * (EARTH_RADIUS_M / radius) ** 2
            radius = EARTH_RADIUS_M
        return {"latitude": np.asarray(take("latVertex"), np.float64),
                "longitude": np.asarray(take("lonVertex"), np.float64),
                "corners": np.asarray(take("verticesOnCell"), np.int64) - 1,
                "count": np.asarray(take("nEdgesOnCell"), np.int64), "area_m2": area, "radius_m": radius}


def _outline(latitude, longitude, corners, count, pieces):
    """The cells' edges as directed straight pieces in (longitude, sin latitude): (cell, x0, y0, x1, y1).

    Longitudes run on without a jump round each cell. A cell that holds a pole is closed along the pole's line."""
    cells, width = corners.shape
    slot = np.arange(width)
    used = slot < count[:, None]
    following = np.where(slot + 1 < count[:, None], slot + 1, 0)
    first = np.where(used, corners, corners[:, :1])
    second = np.take_along_axis(first, following, axis=1)
    if first.min() < 0 or first.max() >= latitude.size:
        raise ValueError("a cell names a vertex the mesh does not have")
    # Points along each edge, from the lower-numbered vertex to the higher, so both neighbours get the same words.
    low, high = np.minimum(first, second), np.maximum(first, second)
    point = np.stack((np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)), -1)
    share = np.linspace(0.0, 1.0, pieces + 1)[:, None]
    track = point[low][..., None, :] * (1.0 - share) + point[high][..., None, :] * share
    track /= np.linalg.norm(track, axis=-1, keepdims=True)
    track = np.where((first == low)[..., None, None], track, track[..., ::-1, :])
    lon, y = np.arctan2(track[..., 1], track[..., 0]), track[..., 2]
    turn = lambda d: (d + np.pi) % (2.0 * np.pi) - np.pi  # noqa: E731
    step = turn(np.diff(lon, axis=-1)) * used[..., None]
    end = np.cumsum(step.reshape(cells, -1), axis=1)
    x1 = lon[:, 0, 0][:, None] + end
    x0 = np.concatenate((lon[:, :1, 0], x1[:, :-1]), axis=1)
    y0, y1 = y[..., :-1].reshape(cells, -1), y[..., 1:].reshape(cells, -1)
    keep = np.repeat(used, pieces, axis=1)
    owner = np.broadcast_to(np.arange(cells)[:, None], keep.shape)
    rows = [np.stack([a[keep] for a in (owner, x0, y0, x1, y1)])]
    for cell in np.nonzero(np.abs(end[:, -1]) > np.pi)[0]:
        start, stop, height = x0[cell, 0], x1[cell, -1], y0[cell, 0]
        pole = np.sign(np.sum(point[first[cell, :count[cell]], 2]))
        rows.append(np.array([[cell, stop, height, stop, pole], [cell, stop, pole, start, pole],
                              [cell, start, pole, start, height]]).T)
    return np.concatenate(rows, axis=1)


def _cut(pieces, edges_x, edges_y, period):
    """Every piece cut where it crosses a box edge: (cell, column, row, x middle, dy). Columns count on past one turn."""
    owner, x0, y0, x1, y1 = pieces
    columns = edges_x.size - 1

    def column(x):
        turns = np.floor((x - edges_x[0]) / period) if period else 0.0
        inside = np.searchsorted(edges_x, x - turns * period if period else x, side="right") - 1
        return (np.clip(inside, 0, columns - 1) + (turns * columns)).astype(np.int64) if period else inside

    def edge(k):
        return edges_x[k % columns] + (k // columns) * period if period else edges_x[k]

    cuts = []
    for lo, hi, a, b, line in (
            (column(np.minimum(x0, x1)), column(np.maximum(x0, x1)), x0, x1, edge),
            (np.searchsorted(edges_y, np.minimum(y0, y1), side="right") - 1,
             np.searchsorted(edges_y, np.maximum(y0, y1), side="right") - 1, y0, y1, lambda k: edges_y[k])):
        number = hi - lo
        which = np.repeat(np.arange(owner.size), number)
        k = lo[which] + 1 + np.arange(which.size) - np.repeat(np.cumsum(number) - number, number)
        with np.errstate(divide="ignore", invalid="ignore"):
            cuts.append((which, np.clip((line(k) - a[which]) / (b[which] - a[which]), 0.0, 1.0)))
    n = owner.size
    which = np.concatenate((np.arange(n), cuts[0][0], cuts[1][0], np.arange(n)))
    at = np.concatenate((np.zeros(n), cuts[0][1], cuts[1][1], np.ones(n)))
    order = np.lexsort((at, which))
    which, at = which[order], at[order]
    same = which[1:] == which[:-1]
    piece, t0, t1 = which[1:][same], at[:-1][same], at[1:][same]
    dx, dy = x1 - x0, y1 - y0
    middle = 0.5 * (t0 + t1)
    xm, ym = x0[piece] + middle * dx[piece], y0[piece] + middle * dy[piece]
    return (owner[piece].astype(np.int64), column(xm), np.searchsorted(edges_y, ym, side="right") - 1, xm,
            (t1 - t0) * dy[piece], edge)


def _areas(pieces, grid):
    """(cell, row, column, area on the unit sphere) of every box a cell touches; signed as the outline runs."""
    edges_x = np.radians(grid.longitude_edges)
    # A row past each end takes what lies outside a source that does not reach the poles, and is dropped below.
    edges_y = np.concatenate(([-2.0], np.sin(np.radians(grid.latitude_edges)), [2.0]))
    period = 2.0 * np.pi if grid.periodic else None
    columns = edges_x.size - 1
    if period is None:
        centre = 0.5 * (edges_x[0] + edges_x[-1])
        first = np.unique(pieces[0].astype(np.int64), return_index=True)
        shift = np.zeros(int(pieces[0].max()) + 1)
        x = pieces[1][first[1]]
        shift[first[0]] = np.round((centre - x) / (2.0 * np.pi)) * 2.0 * np.pi
        move = shift[pieces[0].astype(np.int64)]
        pieces = np.stack((pieces[0], pieces[1] + move, pieces[2], pieces[3] + move, pieces[4]))
        edges_x = np.concatenate(([edges_x[0] - 20.0], edges_x, [edges_x[-1] + 20.0]))
    cell, col, row, xm, dy, edge = _cut(pieces, edges_x, edges_y, period)
    # Each cell's window of boxes, laid end to end in one array.
    cells = int(cell.max()) + 1
    low = np.full((2, cells), np.iinfo(np.int64).max)
    high = np.full((2, cells), np.iinfo(np.int64).min)
    for axis, values in enumerate((col, row)):
        np.minimum.at(low[axis], cell, values)
        np.maximum.at(high[axis], cell, values)
    held = high[0] >= low[0]
    wide, tall = np.where(held, high[0] - low[0] + 1, 0), np.where(held, high[1] - low[1] + 1, 0)
    size = wide * tall
    at = np.concatenate(([0], np.cumsum(size)))
    place = at[cell] + (row - low[1][cell]) * wide[cell] + col - low[0][cell]
    here = np.bincount(place, weights=dy * (xm - edge(col + 1)), minlength=at[-1])
    cover = np.bincount(place, weights=dy, minlength=at[-1])
    owner = np.repeat(np.arange(cells), size)
    inside = np.arange(at[-1]) - at[owner]
    c, r = low[0][owner] + inside % wide[owner], low[1][owner] + inside // wide[owner]
    # The pieces of a closed outline add up to nothing along each row, so one running sum serves every window.
    left = np.concatenate(([0.0], np.cumsum(cover)[:-1]))
    left[inside % wide[owner] == 0] = 0.0
    area = here - left * (edge(c + 1) - edge(c))
    r = r - 1
    if period is None:
        c = c - 1
        ok = (c >= 0) & (c < columns)
    else:
        c, ok = c % columns, np.ones(c.size, bool)
    ok &= (r >= 0) & (r < grid.shape[0]) & (area != 0.0)
    return owner[ok], r[ok], c[ok], area[ok]


class Overlap:
    """The shared areas of one source grid and one mesh (or any polygons given as :func:`mesh_polygons` gives them)."""

    def __init__(self, grid: SourceGrid, polygons: dict, *, pieces: int = EDGE_PIECES, block: int = 20000):
        self.grid, self.cells = grid, int(polygons["corners"].shape[0])
        self.radius_m = float(polygons["radius_m"])
        self.cell_area_m2 = np.asarray(polygons["area_m2"], np.float64)
        parts, whole = [], np.zeros(self.cells)
        for begin in range(0, self.cells, block):
            part = slice(begin, begin + block)
            outline = _outline(polygons["latitude"], polygons["longitude"], polygons["corners"][part],
                               polygons["count"][part], pieces)
            cell, row, column, area = _areas(outline, grid)
            here = int(polygons["corners"][part].shape[0])
            outline_area = np.bincount(outline[0].astype(np.int64),
                                       weights=0.5 * (outline[1] + outline[3]) * (outline[4] - outline[2]), minlength=here)
            whole[part] = np.abs(outline_area)
            area = area * np.sign(outline_area)[cell]
            keep = area > 1e-14 * whole[part][cell]
            parts.append((cell[keep] + begin, row[keep] * grid.shape[1] + column[keep], area[keep]))
        self.cell, self.box, self.area = (np.concatenate(values) for values in zip(*parts))
        self.outline_area = whole
        #: The part of each cell the source grid covers (1 inside a global source).
        self.covered = self._sum(self.area) / whole

    def _sum(self, weights) -> np.ndarray:
        return np.bincount(self.cell, weights=weights, minlength=self.cells)

    def _values(self, field) -> np.ndarray:
        field = np.asarray(field)
        if field.shape != self.grid.shape:
            raise ValueError(f"a field of {field.shape} on a source grid of {self.grid.shape}")
        return field.reshape(-1)[self.box].astype(np.float64)

    def integral(self, field) -> np.ndarray:
        """The amount in each cell: a flux per m2 summed over the area (m2) each box shares with the cell."""
        return self._sum(self._values(field) * self.area) * self.radius_m ** 2

    def flux(self, field) -> np.ndarray:
        """:meth:`integral` per m2 of the mesh's own cell area, so that flux times areaCell is the source's amount."""
        return self.integral(field) / self.cell_area_m2

    def mean(self, field, weight=None) -> tuple[np.ndarray, np.ndarray]:
        """The mean of ``field`` over each cell and the sum of its weights (m2). NaN where the weights add to nothing.

        ``weight`` (on the source grid, zero or more) says how much each box counts, beside its shared area. A box with
        no weight is not read, so its value may be missing."""
        area = self.area if weight is None else self.area * self._values(weight)
        value = self._values(field)
        if weight is not None:
            value = np.where(area > 0.0, value, 0.0)
        total = self._sum(area)
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._sum(value * area) / total, total * self.radius_m ** 2

    def totals(self, field) -> dict:
        """What the source holds over its whole grid and what reached the cells, both as amounts.

        The first is summed from the boxes alone, without the weights: on a global mesh the two must agree. For any
        mesh, ``largest_share_of_a_box`` says that no box was given out more than once."""
        everywhere = float(np.sum(np.asarray(field, np.float64) * self.grid.box_area())) * self.radius_m ** 2
        cells = float(np.sum(self.integral(field)))
        shared = np.bincount(self.box, weights=self.area, minlength=self.grid.shape[0] * self.grid.shape[1])
        return {"source_whole_grid": everywhere, "on_the_cells": cells,
                "largest_share_of_a_box": float(np.max(shared / self.grid.box_area().reshape(-1)))}


__all__ = ["EARTH_RADIUS_M", "Overlap", "SourceGrid", "mesh_polygons"]
