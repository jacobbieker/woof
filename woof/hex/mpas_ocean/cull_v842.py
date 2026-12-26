"""MPAS-Tools 2.2.2's ``MpasCellCuller.x``, word for word, and the atmosphere -> ocean mesh maps.

A port of ``mesh_tools/mesh_conversion_tools_netcdf_c/mpas_cell_culler.cpp``
(mpas_tools 2.2.2: the netCDF-C culler the conda package installs as
``MpasCellCuller.x``; compass and v8.4.2's test cases call it) on NumPy arrays: the
same cells, edges and vertices kept, the same renumbering, the same output
variables, dimensions and global attributes, the same ``culled_graph.info``
and ``-c`` cell maps, every word as the C++ writes it (its quirks included,
below). Gate: ``tests/test_mpas_ocean_cull_v842.py`` against the binary run on
QU240, the hex atmosphere's x1.40962 120 km mesh and planar meshes
(``tools/mpas_ocean_cull/make_cull_oracle.py``).

Public API (X1's copy mapper; all indices 0-based, ``-1`` = culled)::

    from woof.hex.mpas_ocean import cull_v842 as cull

    keep = cull.ocean_keep_mask(landmask, cells_on_cell, n_edges_on_cell)   # bool per atm cell
    culled = cull.cull_mesh(mesh, cull_cell=(~keep).astype("int32"))       # mesh: name -> array
    culled.fields["areaCell"]          # the culled mesh, as MpasCellCuller.x writes it
    culled.cell_map                    # old cell -> new cell (or -1); edge_map, vertex_map alike
    culled.cell_to_old                 # new cell -> old cell; edge_to_old, vertex_to_old alike
    ocn = culled.gather_cells(atm_field)            # atm cells -> ocean cells (last axis)
    atm = culled.scatter_cells(ocn, atm_field)      # ocean cells -> atm cells (others kept)
    cull.write_culled_mesh("ocean_mesh.nc", culled)

- :func:`cull_mesh` takes the mesh as a mapping of the culler's input variables
  (``read_mesh`` gives one from a file) and the per-cell ``cullCell`` (1 =
  remove; only the value 1 removes a cell, as in the C++; a cell with
  ``areaCell < 0`` is removed too). ``masks`` applies the culler's
  ``-m`` / ``-i`` / ``-p`` mask files in order (:class:`CellMasks`).
- :func:`ocean_keep_mask` / :func:`ocean_cull_cell`: the ocean cells of a hex
  atmosphere mesh: ``landmask == 0`` in the connected main ocean
  (:func:`woof.hex.ocean_coupled.open_ocean_sea_mask`: the largest connected
  component of water cells over ``cellsOnCell``; inland lakes and seas such as
  the Caspian are culled; its optional lake / GFS fraction masks pass through).

Rules (``markCells`` / ``markVertices`` / ``markEdges``): a cell is kept unless
``cullCell == 1`` or ``areaCell < 0``; a vertex is kept if any of its
``cellsOnVertex`` is kept; an edge is kept if both its vertices are kept and
one of its ``cellsOnEdge`` is kept. Each kind is renumbered in its old order.

Quirks of 2.2.2 the port keeps (the gate grades them):

- ``maxEdges`` shrinks to the largest kept ``nEdgesOnCell``; ``edgesOnCell``
  and ``verticesOnCell`` map every slot ``j < maxEdges`` (the input's padding
  too), an index that is culled or out of range becoming 0. ``cellsOnCell``
  maps only ``j < nEdgesOnCell``; its later slots keep the mapped
  ``edgesOnCell`` words (the C++ reuses one buffer).
- ``edgesOnEdge``: the C++ means to test the NEW cells of the edge but writes
  ``cell1 == cellMap.at(cell1)`` (a comparison, not an assignment), so an edge
  keeps its whole old stencil (a culled edge as 0, its weight kept) whenever
  both its OLD cells exist, and gets an empty one (``nEdgesOnEdge = 0``) only
  on an input boundary edge. ``nEdgesOnEdge`` counts the stencil's valid
  entries (a 0 or out-of-range entry is not counted) and the slots from that
  count on are zeroed. A stencil longer than the new ``maxEdges2`` (its culled cell had
  more sides than any kept one) keeps ``nEdgesOnEdge`` at the old length, its
  slots truncated (the C++ overruns into the next edge's row, which then
  overwrites them).
- ``kiteAreasOnVertex`` is 0 for a culled cell and ``areaTriangle`` is
  re-summed from the kept kites (``0.0 + k0 + k1 + k2``), for every vertex.
- ``cellsOnEdge`` of an edge whose first cell is culled is swapped (the kept
  cell first, then 0) and its ``verticesOnEdge`` swapped with it.
- ``meshDensity`` and ``weightsOnEdge`` are written only when the input has
  them; ``angleEdge`` is always defined, netCDF's fill when the input has none.
- The attributes (:func:`output_attributes`): a text attribute is read with
  one NUL appended, so ``history``, ``parent_id`` and ``mesh_spec`` end in a
  NUL; an absent ``on_a_sphere`` means a plane; ``sphere_radius`` is 0.0 on a
  plane; ``x_period``/``y_period`` only on a periodic mesh; ``parent_id`` is
  the input's ``file_id`` (and ``parent_id``); ``history`` is
  ``"MpasCellCuller.x <in> <out>"`` over the input's; ``Conventions`` is
  ``cf_conventions`` of the input's; ``file_id`` is 10 random characters of
  ``[0-9a-z]`` (:func:`cull_mesh`'s ``file_id``; the gate does not grade it).
  Each variable carries the culler's ``long_name`` / ``units`` /
  ``standard_name`` (:data:`OUTPUT_VARIABLES`).
- The culler reads each variable with an untyped ``nc_get_var``: the input
  must store the indices and ``cullCell`` as int32 and the reals as double,
  as MPAS meshes do (the port converts by value).

Every other input variable (``landmask``, ``bottomDepth``, ``cullCell`` ...)
is dropped, as the culler drops it; carry a cell field over with
:meth:`CulledMesh.gather_cells`.
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

#: the culler's input variables (``readGridInput`` and the map-and-output passes)
INPUT_VARIABLES = (
    "areaCell", "cullCell", "cellsOnVertex", "verticesOnEdge", "cellsOnEdge",
    "xCell", "yCell", "zCell", "latCell", "lonCell", "xEdge", "yEdge", "zEdge", "latEdge", "lonEdge",
    "xVertex", "yVertex", "zVertex", "latVertex", "lonVertex",
    "edgesOnCell", "nEdgesOnCell", "cellsOnCell", "verticesOnCell", "meshDensity",
    "nEdgesOnEdge", "edgesOnEdge", "weightsOnEdge", "dvEdge", "dcEdge", "angleEdge",
    "edgesOnVertex", "kiteAreasOnVertex", "areaTriangle",
)
#: the global attributes the culler reads
INPUT_ATTRIBUTES = ("on_a_sphere", "sphere_radius", "history", "file_id", "parent_id", "mesh_spec",
                    "is_periodic", "x_period", "y_period")
#: the output dimensions, in the order the culler defines them (``Time`` is unlimited, size 0)
OUTPUT_DIMS = ("nCells", "nEdges", "nVertices", "TWO", "vertexDegree", "Time", "maxEdges", "maxEdges2")
#: the output variables in the order the culler defines them: (name, dims, long_name, units, standard_name);
#: a lat/lon standard_name only on a sphere
OUTPUT_VARIABLES = (
    ("latCell", ("nCells",), "latitude of cell centers", "radians", "latitude"),
    ("lonCell", ("nCells",), "longitude of cell centers", "radians", "longitude"),
    ("xCell", ("nCells",), "x coordinate of cell centers", "m", ""),
    ("yCell", ("nCells",), "y coordinate of cell centers", "m", ""),
    ("zCell", ("nCells",), "z coordinate of cell centers", "m", ""),
    ("indexToCellID", ("nCells",), "global index of each cell", "", ""),
    ("latEdge", ("nEdges",), "latitude of edge midpoints", "radians", "latitude"),
    ("lonEdge", ("nEdges",), "longitude of edge midpoints", "radians", "longitude"),
    ("xEdge", ("nEdges",), "x coordinate of edge midpoints", "m", ""),
    ("yEdge", ("nEdges",), "y coordinate of edge midpoints", "m", ""),
    ("zEdge", ("nEdges",), "z coordinate of edge midpoints", "m", ""),
    ("indexToEdgeID", ("nEdges",), "global index of each edge", "", ""),
    ("latVertex", ("nVertices",), "latitude of vertices", "radians", "latitude"),
    ("lonVertex", ("nVertices",), "longitude of vertices", "radians", "longitude"),
    ("xVertex", ("nVertices",), "x coordinate of vertices", "m", ""),
    ("yVertex", ("nVertices",), "y coordinate of vertices", "m", ""),
    ("zVertex", ("nVertices",), "z coordinate of vertices", "m", ""),
    ("indexToVertexID", ("nVertices",), "global index of each vertex", "", ""),
    ("nEdgesOnCell", ("nCells",), "number of edges that border each cell", "", ""),
    ("edgesOnCell", ("nCells", "maxEdges"), "edges that border each cell", "", ""),
    ("cellsOnCell", ("nCells", "maxEdges"), "cells that neighbor each cell", "", ""),
    ("verticesOnCell", ("nCells", "maxEdges"), "vertices that border each cell", "", ""),
    ("areaCell", ("nCells",), "area of each cell in the primal mesh", "m2", "cell_area"),
    ("meshDensity", ("nCells",), "value of the density function used to generate the mesh", "1", ""),
    ("verticesOnEdge", ("nEdges", "TWO"), "vertices that straddle each edge", "", ""),
    ("cellsOnEdge", ("nEdges", "TWO"), "cells that straddle each edge", "", ""),
    ("nEdgesOnEdge", ("nEdges",), "number of edges that border the cells that straddle each edge", "", ""),
    ("edgesOnEdge", ("nEdges", "maxEdges2"), "edges that border the cells that straddle each edge", "", ""),
    ("weightsOnEdge", ("nEdges", "maxEdges2"),
     "weights for reconstructing tangential velocity from edges on edge", "1", ""),
    ("dvEdge", ("nEdges",), "distance between the vertices at the ends of each edge", "m", ""),
    ("dcEdge", ("nEdges",), "distance between the centers of the cells on each edge", "m", ""),
    ("angleEdge", ("nEdges",), "angle between the normal of each edge and local east", "radians", ""),
    ("edgesOnVertex", ("nVertices", "vertexDegree"), "edges that share each vertex", "", ""),
    ("cellsOnVertex", ("nVertices", "vertexDegree"), "cells that share each vertex", "", ""),
    ("areaTriangle", ("nVertices",), "area of each triangle in the dual mesh", "m2", ""),
    ("kiteAreasOnVertex", ("nVertices", "vertexDegree"),
     "area of the part of each dual cell in each cell on the vertex", "m2", ""),
)
#: netCDF's default double fill (``angleEdge`` is defined but never written when the input has none)
NC_FILL_DOUBLE = 9.969209968386869e+36

MERGE, INVERT, PRESERVE = "-m", "-i", "-p"
_ID_ALPHABET = string.digits + string.ascii_lowercase


class CullError(ValueError):
    """Where the C++ stops (``std::vector::at`` out of range): an index the mesh does not hold."""


@dataclass(frozen=True)
class CellMasks:
    """One ``-m`` / ``-i`` / ``-p`` masks file (``mergeCellMasks``): ``regionCellMasks``
    (nCells, nRegions), ``transectCellMasks`` (nCells, nTransects), ``cellSeedMask``
    (nCells); absent ones are 0, as the culler reads them."""
    op: str
    region_cell_masks: np.ndarray | None = None
    transect_cell_masks: np.ndarray | None = None
    cell_seed_mask: np.ndarray | None = None


@dataclass(frozen=True)
class CulledMesh:
    """The culler's output and the index maps (0-based; ``-1`` = culled).

    ``fields``: name -> array in :data:`OUTPUT_VARIABLES` order (int32 / float64,
    as written); ``dims``: :data:`OUTPUT_DIMS` sizes; ``attributes``: the global
    attributes in the culler's order; ``graph_info``: ``culled_graph.info``;
    ``cell_map`` / ``edge_map`` / ``vertex_map``: old index -> new index or -1;
    ``cell_to_old`` / ``edge_to_old`` / ``vertex_to_old``: new index -> old index
    (``cellMapBackward.txt``)."""
    fields: dict
    dims: dict
    attributes: dict
    graph_info: str
    variable_attributes: dict
    cell_map: np.ndarray
    edge_map: np.ndarray
    vertex_map: np.ndarray
    cell_to_old: np.ndarray = field(init=False)
    edge_to_old: np.ndarray = field(init=False)
    vertex_to_old: np.ndarray = field(init=False)

    def __post_init__(self):
        for name in ("cell", "edge", "vertex"):
            fwd = getattr(self, f"{name}_map")
            object.__setattr__(self, f"{name}_to_old", np.flatnonzero(fwd >= 0).astype(np.int64))

    def gather_cells(self, values, axis: int = -1):
        """The ocean cells' values of an atmosphere cell field (``values`` indexed by old cell on ``axis``)."""
        return np.take(values, self.cell_to_old, axis=axis)

    def scatter_cells(self, values, into, axis: int = -1):
        """``into`` (an atmosphere cell field, copied) with the ocean cells set from ``values``."""
        out = np.array(into, copy=True)
        idx = [slice(None)] * out.ndim
        idx[axis] = self.cell_to_old
        out[tuple(idx)] = values
        return out

    def gather_edges(self, values, axis: int = -1):
        return np.take(values, self.edge_to_old, axis=axis)

    def gather_vertices(self, values, axis: int = -1):
        return np.take(values, self.vertex_to_old, axis=axis)

    def cell_map_forward_text(self) -> str:
        """``cellMapForward.txt`` (``-c``): each old cell's new index, -1 if culled."""
        return "".join(f"{int(v)}\n" for v in self.cell_map)

    def cell_map_backward_text(self) -> str:
        """``cellMapBackward.txt`` (``-c``): each new cell's old index."""
        return "".join(f"{int(v)}\n" for v in self.cell_to_old)


# -- marking ---------------------------------------------------------------------------------------

def merge_cell_masks(cull_cell: np.ndarray, masks: CellMasks) -> np.ndarray:
    """``mergeCellMasks``: fold one masks file into ``cullCell``."""
    cull = np.asarray(cull_cell, dtype=np.int32).copy()
    n = cull.size
    flat = (np.zeros(n, np.int32) if masks.cell_seed_mask is None
            else np.asarray(masks.cell_seed_mask).astype(np.int32).reshape(n))
    for extra in (masks.region_cell_masks, masks.transect_cell_masks):
        if extra is not None:
            arr = np.asarray(extra).astype(np.int32).reshape(n, -1)
            for j in range(arr.shape[1]):
                flat = np.maximum(flat, arr[:, j])
    if masks.op in (MERGE, INVERT):
        if masks.op == INVERT:
            flat = np.fmod(flat + 1, 2).astype(np.int32)   # C's %: truncated, a negative word stays negative
        cull = np.maximum(cull, flat)
    elif masks.op == PRESERVE:
        cull = np.where((flat != 0) & (cull != 0), 0, cull).astype(np.int32)
    else:
        raise ValueError(f"mask op {masks.op!r}: one of {MERGE!r}, {INVERT!r}, {PRESERVE!r}")
    return cull


def mark_cells(area_cell: np.ndarray, cull_cell: np.ndarray) -> np.ndarray:
    """``markCells``: old cell -> new cell, -1 where ``areaCell < 0`` or ``cullCell == 1``."""
    remove = (np.asarray(area_cell) < 0) | (np.asarray(cull_cell) == 1)
    return _renumber(~remove)


def mark_vertices(cells_on_vertex0: np.ndarray, cell_map: np.ndarray) -> np.ndarray:
    """``markVertices``: a vertex is kept if any of its cells (0-based, -1 none) is kept."""
    cov = cells_on_vertex0
    _check_index(cov[cov != -1], cell_map.size, "cellsOnVertex")
    kept = np.where(cov != -1, cell_map[np.where(cov != -1, cov, 0)] != -1, False)
    return _renumber(kept.any(axis=1))


def mark_edges(vertices_on_edge0: np.ndarray, cells_on_edge0: np.ndarray, vertex_map: np.ndarray,
               cell_map: np.ndarray) -> np.ndarray:
    """``markEdges``: kept if both vertices are kept and one of its cells is."""
    v1, v2 = vertices_on_edge0[:, 0], vertices_on_edge0[:, 1]
    c1, c2 = cells_on_edge0[:, 0], cells_on_edge0[:, 1]
    has_v2 = v2 != -1
    _check_index(v1[has_v2], vertex_map.size, "verticesOnEdge")
    _check_index(v2[has_v2], vertex_map.size, "verticesOnEdge")
    keep = np.where(has_v2, (vertex_map[np.where(has_v2, v1, 0)] != -1)
                    & (vertex_map[np.where(has_v2, v2, 0)] != -1), False)
    # the cell test runs only while keep is true (C's &&)
    _check_index(c1[keep], cell_map.size, "cellsOnEdge")
    _check_index(c2[keep & (c2 != -1)], cell_map.size, "cellsOnEdge")
    k1 = cell_map[np.where(keep, c1, 0)] != -1
    k2 = np.where(c2 != -1, cell_map[np.where(keep & (c2 != -1), c2, 0)] != -1, False)
    keep = keep & np.where(c2 != -1, k1 | k2, k1)
    return _renumber(keep)


def _renumber(keep: np.ndarray) -> np.ndarray:
    keep = np.asarray(keep, dtype=bool)
    out = np.full(keep.size, -1, dtype=np.int64)
    out[keep] = np.arange(int(keep.sum()), dtype=np.int64)
    return out


def _check_index(idx: np.ndarray, n: int, what: str) -> None:
    idx = np.asarray(idx)
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise CullError(f"{what}: index outside the mesh (MpasCellCuller.x stops: vector::at out of range)")


def _map_slot(old1: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    """``old - 1`` through ``fwd`` + 1 where ``old - 1`` is in ``[0, len)``, else 0
    (``iEdge != -1 && iEdge < map.size()``: a negative index fails the size_t compare)."""
    i = old1.astype(np.int64) - 1
    ok = (i >= 0) & (i < fwd.size)
    return np.where(ok, fwd[np.where(ok, i, 0)] + 1, 0)


# -- the cull --------------------------------------------------------------------------------------

def _f8(mesh, name):
    return np.asarray(mesh[name]).astype(np.float64, copy=False)


def _i4(mesh, name):
    return np.asarray(mesh[name]).astype(np.int32, copy=False)


def _text_attr(value) -> str:
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, np.ndarray):
        value = value.tobytes().decode() if value.dtype.kind == "S" else str(value)
    return str(value)


def cull_mesh(mesh: Mapping[str, np.ndarray], cull_cell: np.ndarray | None = None, *,
              attributes: Mapping | None = None, masks: Sequence[CellMasks] = (),
              input_name: str = "mesh.nc", output_name: str = "culled_mesh.nc",
              file_id: str | None = None) -> CulledMesh:
    """MpasCellCuller.x on ``mesh`` (its :data:`INPUT_VARIABLES`; ``meshDensity`` may be
    absent: 1.0). ``cull_cell`` (1 = remove) overrides ``mesh["cullCell"]`` (absent: 0);
    ``masks`` are the ``-m``/``-i``/``-p`` files in command-line order; ``attributes`` the
    input's global attributes; ``input_name``/``output_name`` go into ``history`` as the
    command line names them; ``file_id`` defaults to the culler's random 10 characters."""
    attributes = dict(attributes or {})
    area = _f8(mesh, "areaCell")
    n_cells = area.size
    if cull_cell is None:
        cull_cell = mesh["cullCell"] if "cullCell" in mesh else np.zeros(n_cells, np.int32)
    cull = np.asarray(cull_cell).astype(np.int32).reshape(n_cells)
    for m in masks:
        cull = merge_cell_masks(cull, m)

    cov_old = _i4(mesh, "cellsOnVertex")
    voe_old = _i4(mesh, "verticesOnEdge")
    coe_old = _i4(mesh, "cellsOnEdge")
    n_vertices, vertex_degree = cov_old.shape
    n_edges = voe_old.shape[0]
    eoc_old = _i4(mesh, "edgesOnCell")
    max_edges = eoc_old.shape[1]

    cell_map = mark_cells(area, cull)
    vertex_map = mark_vertices(cov_old - 1, cell_map)
    edge_map = mark_edges(voe_old - 1, coe_old - 1, vertex_map, cell_map)
    kc, ke, kv = cell_map >= 0, edge_map >= 0, vertex_map >= 0
    nc_new, ne_new, nv_new = int(kc.sum()), int(ke.sum()), int(kv.sum())

    f: dict[str, np.ndarray] = {}
    # mapAndOutputGridCoordinates
    for kind, keep, n_new in (("Cell", kc, nc_new), ("Edge", ke, ne_new), ("Vertex", kv, nv_new)):
        for c in ("lat", "lon", "x", "y", "z"):
            f[f"{c}{kind}"] = _f8(mesh, f"{c}{kind}")[keep]
        f[f"indexTo{kind}ID"] = np.arange(1, n_new + 1, dtype=np.int32)

    # mapAndOutputCellFields
    nec_old = _i4(mesh, "nEdgesOnCell")
    nec_new = nec_old[kc]
    max_edges_new = int(nec_new.max()) if nc_new else 0
    if max_edges_new > max_edges:
        raise CullError("nEdgesOnCell exceeds maxEdges")
    f["nEdgesOnCell"] = nec_new.astype(np.int32)
    eoc_new = _map_slot(eoc_old[kc, :max_edges_new], edge_map)
    f["edgesOnCell"] = eoc_new.astype(np.int32)
    coc_old = _i4(mesh, "cellsOnCell")[kc, :max_edges_new].astype(np.int64)
    used = np.arange(max_edges_new)[None, :] < nec_new[:, None]
    coc = coc_old - 1
    in_use_valid = used & (coc != -1)
    _check_index(coc[in_use_valid & (coc < n_cells)], n_cells, "cellsOnCell")
    ok = in_use_valid & (coc < n_cells)
    mapped = np.where(ok, cell_map[np.where(ok, coc, 0)], -1)
    coc_new = np.where(used, np.where(mapped != -1, mapped + 1, 0), eoc_new)   # later slots: the edges' words
    f["cellsOnCell"] = coc_new.astype(np.int32)
    graph_edges = int(np.count_nonzero(used & (mapped != -1))) // 2
    f["verticesOnCell"] = _map_slot(_i4(mesh, "verticesOnCell")[kc, :max_edges_new], vertex_map).astype(np.int32)
    f["areaCell"] = area[kc]
    if "meshDensity" in mesh:                  # optional: not written when the input has none
        f["meshDensity"] = _f8(mesh, "meshDensity")[kc]
    lines = [f"{nc_new} {graph_edges}\n"]
    for row, n in zip(f["cellsOnCell"], nec_new):
        lines.append("".join(f"{int(v)} " for v in row[:n] if v != 0) + "\n")
    graph_info = "".join(lines)

    # mapAndOutputEdgeFields
    c1, c2 = coe_old[ke, 0].astype(np.int64) - 1, coe_old[ke, 1].astype(np.int64) - 1
    v1, v2 = voe_old[ke, 0].astype(np.int64) - 1, voe_old[ke, 1].astype(np.int64) - 1
    m1 = np.where(c1 != -1, cell_map[np.where(c1 != -1, c1, 0)], -1)
    m2 = np.where(c2 != -1, cell_map[np.where(c2 != -1, c2, 0)], -1)
    mv1 = np.where(v1 >= 0, vertex_map[np.where(v1 >= 0, v1, 0)], -1)
    mv2 = np.where(v2 >= 0, vertex_map[np.where(v2 >= 0, v2, 0)], -1)
    # cell1 first unless it is missing or culled (then the kept cell2 first, the vertices swapped)
    first_kept = (c1 != -1) & (m1 != -1)
    coe_new = np.stack([np.where(first_kept, m1 + 1, m2 + 1),
                        np.where(first_kept & (c2 != -1) & (m2 != -1), m2 + 1, 0)], axis=1)
    voe_new = np.stack([np.where(first_kept, mv1 + 1, mv2 + 1), np.where(first_kept, mv2 + 1, mv1 + 1)], axis=1)
    f["verticesOnEdge"] = voe_new.astype(np.int32)
    f["cellsOnEdge"] = coe_new.astype(np.int32)

    max_edges2_new = 2 * max_edges_new
    neoe_old = _i4(mesh, "nEdgesOnEdge")[ke].astype(np.int64)
    eoe_old = _i4(mesh, "edgesOnEdge")[:, :2 * max_edges][ke].astype(np.int64)
    has_weights = "weightsOnEdge" in mesh      # optional: not written when the input has none
    woe_old = (_f8(mesh, "weightsOnEdge")[:, :2 * max_edges][ke] if has_weights
               else np.zeros(eoe_old.shape, np.float64))
    width = max(max_edges2_new, int(neoe_old.max()) if ne_new else 0)
    eoe_old = _pad(eoe_old, width, 0)
    woe_old = _pad(woe_old, width, 0.0)
    interior = (c1 != -1) & (c2 != -1)       # the OLD cells: `cell1 == cellMap.at(cell1)` assigns nothing
    j = np.arange(width)[None, :]
    in_stencil = interior[:, None] & (j < neoe_old[:, None])
    eoe = eoe_old - 1
    valid = in_stencil & (eoe != -1) & (eoe >= 0) & (eoe < n_edges)
    count = valid.sum(axis=1)
    live = j < count[:, None]
    eoe_new = np.where(live & valid, edge_map[np.where(valid, eoe, 0)] + 1, 0)
    woe_new = np.where(live & valid, woe_old, 0.0)
    f["nEdgesOnEdge"] = count.astype(np.int32)
    f["edgesOnEdge"] = eoe_new[:, :max_edges2_new].astype(np.int32)
    if has_weights:
        f["weightsOnEdge"] = woe_new[:, :max_edges2_new].astype(np.float64)
    f["dcEdge"] = _f8(mesh, "dcEdge")[ke]
    f["dvEdge"] = _f8(mesh, "dvEdge")[ke]
    # always defined; never written (netCDF's fill) when the input has none
    f["angleEdge"] = _f8(mesh, "angleEdge")[ke] if "angleEdge" in mesh else np.full(ne_new, NC_FILL_DOUBLE)

    # mapAndOutputVertexFields
    cov = cov_old[kv].astype(np.int64) - 1
    eov = _i4(mesh, "edgesOnVertex")[kv].astype(np.int64) - 1
    kites = _f8(mesh, "kiteAreasOnVertex")[kv]
    _check_index(cov[cov != -1], n_cells, "cellsOnVertex")
    _check_index(eov[eov != -1], n_edges, "edgesOnVertex")
    cmap = np.where(cov != -1, cell_map[np.where(cov != -1, cov, 0)], -1)
    cov_new = np.where(cov != -1, cmap + 1, 0)
    kite_new = np.where((cov != -1) & (cmap != -1), kites, 0.0)
    area_tri = np.zeros(nv_new, np.float64)
    for k in range(vertex_degree):
        area_tri = area_tri + kite_new[:, k]
    f["edgesOnVertex"] = np.where(eov != -1, edge_map[np.where(eov != -1, eov, 0)] + 1, 0).astype(np.int32)
    f["cellsOnVertex"] = cov_new.astype(np.int32)
    f["areaTriangle"] = area_tri
    f["kiteAreasOnVertex"] = kite_new.astype(np.float64)

    fields = {spec[0]: f[spec[0]] for spec in OUTPUT_VARIABLES if spec[0] in f}
    dims = {"nCells": nc_new, "nEdges": ne_new, "nVertices": nv_new, "TWO": 2, "vertexDegree": vertex_degree,
            "Time": 0, "maxEdges": max_edges_new, "maxEdges2": max_edges2_new}
    out_attrs = output_attributes(attributes, input_name, output_name, file_id)
    spherical = out_attrs["on_a_sphere"] == "YES"
    var_attrs = {}
    for name, _, long_name, units, std in OUTPUT_VARIABLES:
        a = {"long_name": long_name}
        if units:
            a["units"] = units
        if std and (spherical or std not in ("latitude", "longitude")):
            a["standard_name"] = std
        var_attrs[name] = a
    return CulledMesh(fields=fields, dims=dims, attributes=out_attrs,
                      variable_attributes={n: var_attrs[n] for n in fields},
                      graph_info=graph_info, cell_map=cell_map, edge_map=edge_map, vertex_map=vertex_map)


def _pad(a: np.ndarray, width: int, fill) -> np.ndarray:
    if a.shape[1] >= width:
        return a[:, :width]
    out = np.full((a.shape[0], width), fill, dtype=a.dtype)
    out[:, :a.shape[1]] = a
    return out


def output_attributes(attributes: Mapping, input_name: str = "mesh.nc", output_name: str = "culled_mesh.nc",
                      file_id: str | None = None) -> dict:
    """``outputGridAttributes`` from the input's global ``attributes`` (as netCDF4-python reads them).

    The culler reads a text attribute with ``ncutil::get_str``: the stored characters and one NUL
    (``resize(len + 1)``), so ``history``, ``parent_id`` and ``mesh_spec`` carry that NUL into
    the output. An absent attribute keeps the culler's global default: ``on_a_sphere`` NO (a
    zero-initialised bool), ``sphere_radius`` / ``x_period`` / ``y_period`` 0.0, ``mesh_spec``
    "1.0", the others "". ``Conventions`` is ``cf_conventions`` of the input's (its first
    ``CF-*`` entry or CF-1.8, the other entries, MPAS added when missing)."""
    def text(name):
        return _text_attr(attributes[name]) + "\0" if name in attributes else None

    def number(name):
        return float(np.asarray(attributes[name]).ravel()[0]) if name in attributes else 0.0

    spherical = "YES" in (text("on_a_sphere") or "")
    periodic = "YES" in (text("is_periodic") or "")
    in_history = text("history") or ""
    in_file_id = text("file_id") or ""
    in_parent_id = text("parent_id") or ""
    in_mesh_spec = text("mesh_spec") if "mesh_spec" in attributes else "1.0"
    out: dict = {}
    if not spherical:
        out["on_a_sphere"] = "NO"
        out["sphere_radius"] = 0.0
    else:
        out["on_a_sphere"] = "YES"
        out["sphere_radius"] = number("sphere_radius")
    if not periodic:
        out["is_periodic"] = "NO"
    else:
        out["is_periodic"] = "YES"
        out["x_period"] = number("x_period")
        out["y_period"] = number("y_period")
    history = f"MpasCellCuller.x {input_name} {output_name}"
    if in_history:
        history += "\n" + in_history
    if in_file_id:
        parent = in_file_id
        if in_parent_id:
            parent += "\n" + in_parent_id
        out["parent_id"] = parent
    out["history"] = history
    out["mesh_spec"] = in_mesh_spec
    out["Conventions"] = cf_conventions(text("Conventions") or "")
    out["source"] = "MpasCellCuller.x"
    out["file_id"] = file_id if file_id is not None else "".join(random.choice(_ID_ALPHABET) for _ in range(10))
    return out


def cf_conventions(conventions: str) -> str:
    """mpas_tools' ``cf_conventions`` (string_utils.h): blanks/commas/NULs split the entries; the
    first ``CF-*`` entry (or CF-1.8) leads, the others follow, MPAS appended when absent."""
    cf, rest, mpas = "", "", False
    for item in conventions.replace(",", " ").replace("\0", " ").split():
        if item.startswith("CF-"):
            cf = cf or item
            continue
        mpas = mpas or item == "MPAS"
        rest += " " + item
    if not cf:
        cf = "CF-1.8"
    if not mpas:
        rest += " MPAS"
    return cf + rest


# -- files -----------------------------------------------------------------------------------------

def read_mesh(path) -> tuple[dict, dict]:
    """The culler's input variables and global attributes from an MPAS mesh file
    (``stream_io_v842.read_mesh_file``)."""
    from woof.hex.mpas_ocean import stream_io_v842
    variables, attributes, _ = stream_io_v842.read_mesh_file(path, INPUT_VARIABLES)
    return variables, attributes


def read_masks(path, op: str) -> CellMasks:
    """A ``-m``/``-i``/``-p`` masks file."""
    from woof.hex.mpas_ocean import stream_io_v842
    v, _, _ = stream_io_v842.read_mesh_file(path, ("regionCellMasks", "transectCellMasks", "cellSeedMask"))
    return CellMasks(op=op, region_cell_masks=v.get("regionCellMasks"),
                     transect_cell_masks=v.get("transectCellMasks"), cell_seed_mask=v.get("cellSeedMask"))


def write_culled_mesh(path, culled: CulledMesh, *, graph_info: bool = False, cell_maps: bool = False) -> None:
    """Write ``culled`` as MpasCellCuller.x does (64-bit-offset netCDF; ``culled_graph.info``
    and the ``-c`` map files beside it when asked)."""
    from pathlib import Path

    from woof.hex.mpas_ocean import stream_io_v842
    dims = {name: culled.dims[name] for name in OUTPUT_DIMS}
    variables = {name: (dn, culled.fields[name], culled.variable_attributes[name])
                 for name, dn, *_ in OUTPUT_VARIABLES if name in culled.fields}
    stream_io_v842.write_mesh_file(path, dims=dims, variables=variables, attributes=culled.attributes)
    here = Path(path).parent
    if graph_info:
        (here / "culled_graph.info").write_text(culled.graph_info)
    if cell_maps:
        (here / "cellMapForward.txt").write_text(culled.cell_map_forward_text())
        (here / "cellMapBackward.txt").write_text(culled.cell_map_backward_text())


# -- the hex atmosphere's ocean --------------------------------------------------------------------

def ocean_keep_mask(landmask, cells_on_cell, n_edges_on_cell, **open_ocean_options) -> np.ndarray:
    """The atmosphere cells the ocean keeps: ``landmask == 0`` in the connected main ocean
    (``ocean_coupled.open_ocean_sea_mask``; ``cells_on_cell`` 1-based as in the file;
    ``open_ocean_options``: its ``lakemask`` / ``gfs_*`` masks)."""
    from woof.hex.ocean_coupled import open_ocean_sea_mask
    return np.asarray(open_ocean_sea_mask(landmask, cells_on_cell=cells_on_cell,
                                          n_edges_on_cell=n_edges_on_cell, **open_ocean_options), dtype=bool)


def ocean_cull_cell(landmask, cells_on_cell, n_edges_on_cell, **open_ocean_options) -> np.ndarray:
    """``cullCell`` (int32, 1 = remove) for :func:`cull_mesh` from :func:`ocean_keep_mask`."""
    return (~ocean_keep_mask(landmask, cells_on_cell, n_edges_on_cell, **open_ocean_options)).astype(np.int32)
