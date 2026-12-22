"""The history frames of an adapting run on one mesh, so ensemble members that adapt on their own can be compared.

Every member of an ensemble refines where its own storm is, so at one valid time the members stand on different meshes
and a mean, a spread or a covariance over them has no common cell.  ``woof hex amr frames RUN --out DIR`` writes each
closed frame on one mesh: the run's first (the base mesh members of one case share), or the one of ``--onto FRAME``.

A cell both meshes share keeps its words.  Elsewhere the rules are those of a mesh change (:mod:`woof.hex.moving_physics`):
the atmosphere and the surface fluxes take the area mean of what the cell covers (:class:`woof.hex.cell_map.CellMap`),
winds as vectors; categories, the soil and the snow come from the donor it covers most of.  Heights are averaged with the
fields, so each column stays the one the model had.  The wind normal to an edge is copied where both its cells are shared
and made from the cell winds elsewhere.  These frames are for comparison and maps, not a state to restart from: nothing
rebalances them."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from .cell_map import CellMap
from .refine_amr import AmrRefusal

VECTORS = {"uReconstructMeridional": "uReconstructZonal", "v10": "u10"}      # second component: first
SPATIAL = ("nCells", "nEdges", "nVertices")
MESH_DIMENSIONS = SPATIAL + ("maxEdges", "maxEdges2", "vertexDegree", "TWO")
MESH_ATTRIBUTES = ("mesh_spec", "mesh_id", "mesh_epoch", "file_id", "parent_id", "config_len_disp")
#: rain buckets: a count of full buckets beside the remainder; no mean of the pair is the mean rain
BUCKETS = ("i_rainnc", "i_rainc")


def _donor_fields() -> set[str]:
    from .moving_physics import CATEGORIES, LAND_STATE, STATIC

    return {name.split("/", 1)[1] for name in CATEGORIES | LAND_STATE | STATIC} | {
        "smcrel", "smstav", "smstot", "snowc", "snotime", "sst", "sfc_albbck", "sfc_emibck", "sfc_albedo", "sfc_emiss",
        "snoalb", "noahres"}


def _basis(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
    return east, np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)))


def _grid_of(frame: str | Path) -> Path:
    from .refine_nests import START_NAME, frame_mesh

    try:
        grid, _ = frame_mesh(frame)
    except AmrRefusal:
        raise AmrRefusal(f"{frame}: no {START_NAME} beside it names its grid file; give a frame in the folder its "
                         "forecast wrote") from None
    if not grid.is_file():
        raise AmrRefusal(f"{frame} is on {grid}, which is gone; the cells' overlaps are taken from it")
    return grid


class FrameMap:
    """Frames of one mesh onto another.  ``source`` and ``target`` are frames on them; the overlaps are taken from the
    grid files (``grids``, or what the forecasts beside the frames name), because a frame's own areas are float32 and do
    not add up to the globe."""

    def __init__(self, source: str | Path, target: str | Path, *, grids: tuple | None = None) -> None:
        from netCDF4 import Dataset

        self.target = Path(target)
        self.map = CellMap.between(*(grids or (_grid_of(source), _grid_of(target))))
        self.donors = self.map.donors()
        with Dataset(source) as old, Dataset(target) as new:
            self.old, self.new = (_basis(*(np.asarray(d[n][:], np.float64) for n in ("latCell", "lonCell")))
                                  for d in (old, new))
            here, there = (np.asarray(d["cellsOnEdge"][:], np.int64) - 1 for d in (new, old))
            self.edge_cells = here
            normal = np.stack([np.asarray(new[a + "Cell"][:], np.float64) for a in "xyz"])
            normal = normal[:, here[:, 1]] - normal[:, here[:, 0]]
            self.normal = normal / np.sqrt((normal ** 2).sum(0))
        # an edge between two shared cells that are neighbours on both meshes is the same edge
        single = np.diff(self.map.matrix.indptr) == 1
        cells = self.map.matrix.shape[1]
        key = lambda pairs: pairs.min(1) * cells + pairs.max(1)
        order = np.argsort(key(there))
        mine = self.donors[here]
        at = np.minimum(np.searchsorted(key(there)[order], key(mine)), len(order) - 1)
        self.edge = order[at]
        self.same = single[here].all(1) & (key(there)[self.edge] == key(mine))
        self.sign = np.where(there[self.edge, 0] == mine[:, 0], 1.0, -1.0)

    def vector(self, east: np.ndarray, north: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """East and north components (..., cells) on the new mesh, and the vector's x, y, z there."""

        xyz = np.stack([self.map(np.float64(east) * self.old[0][a] + np.float64(north) * self.old[1][a])
                        for a in range(3)])
        out = [sum(xyz[a] * basis[a] for a in range(3)).astype(east.dtype) for basis in self.new]
        single = np.flatnonzero(np.diff(self.map.matrix.indptr) == 1)
        for mapped, source in zip(out, (east, north)):
            mapped[..., single] = source[..., self.donors[single]]
        return out[0], out[1], xyz

    def write(self, frame: str | Path, out: str | Path) -> list[str]:
        """``frame`` on the new mesh as ``out``; returns the variables it leaves out."""

        frame, out = Path(frame), Path(out)
        part = out.with_name(out.name + ".partial")
        try:
            left = self._write(frame, part)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        os.replace(part, out)
        return left

    def _write(self, frame: Path, part: Path) -> list[str]:
        from netCDF4 import Dataset

        donor, left = _donor_fields(), []
        with Dataset(frame) as source, Dataset(self.target) as mesh, Dataset(part, "w", format=source.data_model) as new:
            for data in (source, mesh, new):
                data.set_auto_mask(False)
            for name in BUCKETS:
                if name in source.variables and np.any(source[name][:]):
                    raise AmrRefusal(f"{frame.name}: {name} counts full rain buckets (config_bucket_rainnc / _rainc), and the "
                                     "remainder beside it has no area mean; run the members without rain buckets")
            new.setncatts({name: source.getncattr(name) for name in source.ncattrs()})
            for name in MESH_ATTRIBUTES:                          # these name the mesh: the new one's
                if name in new.ncattrs():
                    new.delncattr(name)
                if name in mesh.ncattrs():
                    new.setncattr(name, mesh.getncattr(name))
            for name, size in source.dimensions.items():
                new.createDimension(name, None if size.isunlimited() else
                                    len(mesh.dimensions[name]) if name in MESH_DIMENSIONS else len(size))

            def put(name: str, values: np.ndarray) -> None:
                like = source[name]
                into = new.createVariable(name, like.dtype, like.dimensions)
                into.setncatts({a: like.getncattr(a) for a in like.ncattrs() if a != "_FillValue"})
                into[:] = values

            def cells_last(name: str) -> tuple[np.ndarray, int]:
                axis = source[name].dimensions.index("nCells")
                return np.moveaxis(source[name][:], axis, -1), axis

            for name, variable in source.variables.items():
                space = [d for d in variable.dimensions if d in SPATIAL]
                if not space:
                    put(name, variable[:])
                elif set(variable.dimensions) <= set(MESH_DIMENSIONS) and name in mesh.variables and name != "snoalb":
                    put(name, mesh[name][:])                      # the mesh itself
                elif space != ["nCells"]:
                    if name != "u" or "uReconstructZonal" not in source.variables:
                        left.append(name)
                elif name in VECTORS and VECTORS[name] in source.variables:
                    first = VECTORS[name]
                    (a, axis), (b, _) = cells_last(first), cells_last(name)
                    east, north, xyz = self.vector(a, b)
                    put(first, np.moveaxis(east, -1, axis)), put(name, np.moveaxis(north, -1, axis))
                    if first == "uReconstructZonal" and "u" in source.variables:
                        put("u", self._edges(source["u"], xyz))
                elif name in VECTORS.values() and any(v == name and k in source.variables for k, v in VECTORS.items()):
                    continue                                      # written with its second component
                else:
                    values, axis = cells_last(name)
                    nearest = name in donor or values.dtype.kind != "f"
                    put(name, np.moveaxis(self.map.nearest(values) if nearest else self.map(values), -1, axis))
            new.setncattr("woof_common_mesh", f"{frame.name} remapped by woof.hex.refine_frames; left out: "
                          + (", ".join(left) or "nothing"))
        return left

    def _edges(self, u: Any, xyz: np.ndarray) -> np.ndarray:
        axis = u.dimensions.index("nEdges")
        values = np.moveaxis(u[:], axis, -1)
        a, b = self.edge_cells.T
        made = sum(0.5 * (xyz[i][..., a] + xyz[i][..., b]) * self.normal[i] for i in range(3)).astype(values.dtype)
        kept = values[..., self.edge] * self.sign.astype(values.dtype)
        return np.moveaxis(np.where(self.same, kept, made), -1, axis)


def common_frames(root: str | Path, out: str | Path, *, onto: str | Path | None = None, log: Any = print) -> list[Path]:
    """Every closed frame of the adapting run ``root`` on one mesh, under ``out`` with its own name."""

    from .refine_nests import by_mesh, closed_frames, run_record

    if run_record(root) is None:
        raise AmrRefusal(f"{root} is not the output of `woof hex amr run` (no amr-run.json)")
    frames = closed_frames(root)
    if not frames:
        raise AmrRefusal(f"{root} has no closed history frame yet")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target, written = Path(onto or frames[0][1]), []
    for (grid, _), paths in by_mesh([path for _, path in frames]):
        mapping = FrameMap(paths[0], target)
        cells = mapping.map.matrix.shape
        same = cells[0] == cells[1] and np.array_equal(mapping.donors, np.arange(cells[0]))
        for path in paths:
            into = out / path.name
            left = [] if same else mapping.write(path, into)
            if same:
                shutil.copyfile(path, into.with_name(into.name + ".partial"))
                os.replace(into.with_name(into.name + ".partial"), into)
            written.append(into)
            log(f"amr frames: {path.name} from {Path(grid).name}, {cells[1]} -> {cells[0]} cells"
                + (f"; left out: {', '.join(left)}" if left else ""))
    return written
