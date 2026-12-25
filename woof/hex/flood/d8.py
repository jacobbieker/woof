"""The D8 grid network the flood schemes route on: EF5's basin carving, node order and cell geometry.

A woof reference implementation of HyDROSLab/EF5's ``CarveBasin`` (src/BasicGrids.cpp) and the grid geometry it
reads from ``LAEAProjection``/``GeographicProjection``, at EF5 commit d71621b948c9e13c4d74c4cd69e11bdf6c09c50a.
EF5 is released into the public domain (the Unlicense, EF5-NOTICE.txt beside this module).  Host-side setup
only (numpy); the schemes upload what they need once.

Inputs are three ``(ny, nx)`` grids on one raster, row 0 the northern row (EF5's ``y``; ``y - 1`` is north):

* ``flow_direction``: D8 drainage directions, either EF5's simple codes (``codes="simple"``: 1 E, 2 NE, 3 N,
  4 NW, 5 W, 6 SW, 7 S, 8 SE, EF5's ``FLOW_DIR``) or ESRI codes (``codes="esri"``: 1 E, 2 SE, 4 S, 8 SW, 16 W,
  32 NW, 64 N, 128 NE, reclassified as EF5's ``ReclassifyDDM`` does).  0 is no data (EF5's ``Check*DDM``).
* ``flow_accumulation``: upstream cell counts (EF5's FAM), excluding the cell itself unless
  ``self_accumulation=True`` (EF5's ``selffam``).  It sizes each basin's walk (EF5 writes past its node vector
  when a FAM undercounts; woof refuses) and sets the channel cells (``fac > th``).
* ``dem``: elevations (m).  EF5 truncates them to whole metres (``long``) for the slope between cells.

``nodata`` marks missing cells in any grid (EF5's ``FixFAM`` blanks a cell in all three when one is missing).
``outlets`` are ``(x, y)`` cells (EF5 gauges): sorted by accumulation, largest first, each one not already inside
a walked basin starts a new basin.

Node order (EF5's, which every scheme keeps for word-exact sums): each basin starts at its outlet (index
``k``, ``downstream[k] = -1``); a stack walk then pops a node and appends its upstream neighbours in direction
order E, NE, N, NW, W, SW, S, SE, each new index one more than the last.  So every node's index is larger than
its downstream node's, EF5's kinematic routing (``KWRoute::Route``) visits nodes from the last index to the first
(headwaters first), and the linear routing visits them first to last.

Arrays on a :class:`D8Grid` (host numpy, one entry per node unless noted):

====================  =========  ================================================================================
``x``, ``y``          int64      the node's cell (column, row)
``cell``              int64      ``y * nx + x``
``downstream``        int64      index of the node it drains to, -1 at an outlet
``fac``               int64      flow accumulation (EF5 ``long``, truncated from the grid)
``slope``             float32    ``max(dz, 1) / hor_len`` with dz in whole metres (EF5's clamp: at least 1 m)
``hor_len``           float32    length (m) from the cell to its downstream cell (EF5 ``GetLen`` for the direction)
``area``              float32    cell area (km2)
``contrib_area``      float32    upstream area including the cell (km2), summed in EF5's order
``dem``               float32    the ``(ny, nx)`` elevation raster as given (not per node; EF5's ``g_DEM``)
``children_ptr``      int64      CSR offsets (n + 1) into ``children``
``children``          int64      each node's upstream neighbours, in DESCENDING index (EF5's kinematic order)
``level_ptr``         int64      CSR offsets (levels + 1) into ``level_nodes``
``level_nodes``       int64      nodes by topological level: level 0 has no upstream neighbour, a node's level is
                                 one more than its highest upstream neighbour's; ascending index within a level
====================  =========  ================================================================================

Projections: ``projection="laea"`` (EF5's equal-area grid: ``cell_size`` metres, diagonal
``sqrt(2 cell_size^2)``, area ``cell_size^2 / 1e6``) reproduces EF5's words exactly; ``projection="geographic"``
(``cell_size`` degrees, ``top`` the latitude of the northern edge) follows ``GeographicProjection`` and calls
the host C library's ``cos``, so its words equal EF5's where that library is the one EF5 links (glibc).
"""
from __future__ import annotations

import math

import numpy as np

#: EF5 FLOW_DIR code -> (dx, dy), y growing southward (Defines.h, BasicGrids.cpp TestUpstream).
OFFSETS = {1: (1, 0), 2: (1, -1), 3: (0, -1), 4: (-1, -1), 5: (-1, 0), 6: (-1, 1), 7: (0, 1), 8: (1, 1)}
#: ESRI drainage code -> EF5 code (BasicGrids.cpp ReclassifyDDM).
ESRI_CODES = {64: 3, 128: 2, 1: 1, 2: 8, 4: 7, 8: 6, 16: 5, 32: 4}
_DIAGONAL = frozenset((2, 4, 6, 8))
_REVERSE = {1: 5, 2: 6, 3: 7, 4: 8, 5: 1, 6: 2, 7: 3, 8: 4}


def _lengths(projection, cell_size, top, ny):
    """Per-row (orthogonal N-S, orthogonal E-W, diagonal) lengths in m and the cell area in km2, float32."""
    f32 = np.float32
    if projection == "laea":
        size = f32(cell_size)  # SetCellSize(float)
        d = float(size)
        sn = np.full(ny, size, np.float32)
        diag = np.full(ny, f32(math.sqrt(d * d + d * d)), np.float32)
        area = np.full(ny, f32(d * d / 1000000.0), np.float32)
        return sn, sn.copy(), diag, area
    if projection == "geographic":
        if top is None:
            raise ValueError("projection='geographic' needs top, the latitude of the grid's northern edge")
        size = f32(cell_size)
        m_sn = size * f32(110574)  # metersSNPerCell = cellSize * 110574, in float
        sn = np.full(ny, m_sn, np.float32)
        ew = np.empty(ny, np.float32)
        diag = np.empty(ny, np.float32)
        area = np.empty(ny, np.float32)
        for row in range(ny):
            lat = f32(float(top) - float(f32(row)) * float(cell_size))  # RefLoc.y = top - (float)y * cellSize
            rad = float(f32(lat / f32(180))) * 3.1415926  # TORADIANS: (y) / 180 * 3.1415926
            c = math.cos(rad)
            ew[row] = f32(float(m_sn) * c)
            diag[row] = f32(math.sqrt((float(m_sn) * c) ** 2 + float(m_sn) ** 2))
            area[row] = (ew[row] * m_sn) / f32(1000000)
        return sn, ew, diag, area
    raise ValueError(f"projection must be 'laea' or 'geographic', not {projection!r}")


class D8Grid:
    """EF5's node network for one raster: see the module docstring for the inputs and arrays."""

    def __init__(self, flow_direction, flow_accumulation, dem, outlets, *, cell_size, codes="simple",
                 self_accumulation=False, nodata=-9999.0, projection="laea", top=None):
        ddm = np.asarray(flow_direction, dtype=np.float64)
        fam = np.asarray(flow_accumulation, dtype=np.float64)
        dem = np.asarray(dem, dtype=np.float32)
        if ddm.ndim != 2 or ddm.shape != fam.shape or ddm.shape != dem.shape:
            raise ValueError(f"flow_direction, flow_accumulation and dem must be one (ny, nx) raster, not "
                             f"{ddm.shape}, {fam.shape}, {dem.shape}")
        self.shape = ny, nx = ddm.shape
        missing = (ddm == nodata) | (fam == nodata) | (dem == np.float32(nodata)) | ~np.isfinite(ddm)
        missing |= ~np.isfinite(fam) | ~np.isfinite(dem)
        code = np.zeros((ny, nx), np.int64)
        valid_codes = ESRI_CODES if codes == "esri" else {c: c for c in OFFSETS} if codes == "simple" else None
        if valid_codes is None:
            raise ValueError(f"codes must be 'simple' or 'esri', not {codes!r}")
        for yy, xx in zip(*np.nonzero(~missing)):
            raw = ddm[yy, xx]
            if raw != int(raw) or (int(raw) != 0 and int(raw) not in valid_codes):
                raise ValueError(f"flow_direction {raw!r} at (x={xx}, y={yy}) is not a {codes} D8 code")
            code[yy, xx] = valid_codes.get(int(raw), 0)
        missing |= code == 0
        code[missing] = 0
        self.codes, self.missing = code, missing
        self.dem = dem.copy()
        self.cell_size, self.projection = float(cell_size), projection
        sn, ew, diag, area = _lengths(projection, cell_size, top, ny)

        def length(direction, row):
            if direction in _DIAGONAL:
                return diag[row]
            return sn[row] if direction in (3, 7) else ew[row]

        # outlets, largest accumulation first (EF5's std::sort, whose order of ties is unspecified;
        # here ties keep the order given), duplicates dropped
        gauges, seen = [], set()
        for x, y in (tuple(int(v) for v in o) for o in outlets):
            if not (0 <= x < nx and 0 <= y < ny):
                raise ValueError(f"outlet ({x}, {y}) is outside the {nx} x {ny} grid")
            if (x, y) not in seen:
                seen.add((x, y))
                gauges.append((x, y))
        if not gauges:
            raise ValueError("at least one outlet is needed")
        fac_grid = np.where(missing, -1, np.trunc(np.where(missing, 0, fam))).astype(np.int64)
        gauges.sort(key=lambda g: -fac_grid[g[1], g[0]])
        gauge_cells = {y * nx + x for x, y in gauges}

        xs, ys, ds, slopes, lens, areas, facs = [], [], [], [], [], [], []
        used, capacity = set(), 0
        for gx, gy in gauges:
            if gy * nx + gx in used:
                continue
            if missing[gy, gx] or fac_grid[gy, gx] < 0:
                raise ValueError(f"outlet ({gx}, {gy}) is in a no-data cell")
            capacity += int(fac_grid[gy, gx]) + (0 if self_accumulation else 1)
            index = len(xs)
            # the outlet: its length and slope towards the cell it drains to, if that cell has an elevation
            dx, dy = OFFSETS[int(code[gy, gx])]
            nxt, nyt = gx + dx, gy + dy
            if 0 <= nxt < nx and 0 <= nyt < ny and dem[nyt, nxt] != np.float32(nodata) and not missing[nyt, nxt]:
                hl = length(int(code[gy, gx]), gy)
                drop = np.float32(dem[gy, gx] - np.float32(int(dem[nyt, nxt])))
                slope = np.float32((1.0 if drop < 1.0 else float(drop)) / float(hl))
            else:
                hl = length(3, gy)
                slope = np.float32(1.0 / float(hl))
            xs.append(gx), ys.append(gy), ds.append(-1), slopes.append(slope), lens.append(hl)
            areas.append(area[gy]), facs.append(int(fac_grid[gy, gx]))
            used.add(gy * nx + gx)
            stack = [index]
            while stack:
                cur = stack.pop()
                cx, cy = xs[cur], ys[cur]
                if cy * nx + cx in gauge_cells:
                    used.add(cy * nx + cx)  # an interior gauge is used up (EF5's SetUsed)
                here = int(dem[cy, cx])
                for direction in range(1, 9):
                    ox, oy = OFFSETS[direction]
                    ux, uy = cx + ox, cy + oy
                    if not (0 <= ux < nx and 0 <= uy < ny) or code[uy, ux] != _REVERSE[direction]:
                        continue
                    if len(xs) >= capacity:
                        raise ValueError(f"the basin of outlet ({gx}, {gy}) holds more cells than its flow "
                                         f"accumulation says ({capacity}): the accumulation grid does not match "
                                         f"the directions (EF5 would write past its node vector)")
                    hl = length(direction, uy)
                    drop = np.float32(int(dem[uy, ux]) - here)
                    xs.append(ux), ys.append(uy), ds.append(cur), lens.append(hl), areas.append(area[uy])
                    slopes.append(np.float32((1.0 if drop < 1.0 else float(drop)) / float(hl)))
                    facs.append(int(fac_grid[uy, ux]))
                    stack.append(len(xs) - 1)

        n = self.n = len(xs)
        self.x, self.y = np.array(xs, np.int64), np.array(ys, np.int64)
        self.cell = self.y * nx + self.x
        self.downstream = np.array(ds, np.int64)
        self.fac = np.array(facs, np.int64)
        self.slope = np.array(slopes, np.float32)
        self.hor_len = np.array(lens, np.float32)
        self.area = np.array(areas, np.float32)
        contrib = self.area.copy()
        for i in range(n - 1, -1, -1):
            if self.downstream[i] >= 0:
                contrib[self.downstream[i]] = np.float32(contrib[self.downstream[i]] + contrib[i])
        self.contrib_area = contrib
        has_down = self.downstream >= 0
        order = np.lexsort((-np.arange(n)[has_down], self.downstream[has_down]))
        self.children = np.arange(n, dtype=np.int64)[has_down][order]
        self.children_ptr = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(self.downstream[has_down], minlength=n), out=self.children_ptr[1:])
        level = np.zeros(n, np.int64)
        for i in range(n - 1, -1, -1):  # children have larger indices, so theirs are final first
            d = self.downstream[i]
            if d >= 0 and level[d] < level[i] + 1:
                level[d] = level[i] + 1
        self.level = level
        self.level_nodes = np.lexsort((np.arange(n), level)).astype(np.int64)
        self.level_ptr = np.zeros(int(level.max()) + 2 if n else 1, np.int64)
        np.cumsum(np.bincount(level, minlength=len(self.level_ptr) - 1), out=self.level_ptr[1:])

    @property
    def levels(self) -> int:
        """Number of topological levels (the longest upstream path, in nodes)."""
        return len(self.level_ptr) - 1

    def channel(self, threshold) -> np.ndarray:
        """EF5's channel cells: ``fac > th`` with the accumulation converted to float32, as EF5 compares its
        ``long`` against the float parameter.  ``threshold`` is a scalar or one value per node."""
        th = np.broadcast_to(np.asarray(threshold, np.float32), (self.n,))
        return self.fac.astype(np.float32) > th

    def node_values(self, values, dtype=np.float32) -> np.ndarray:
        """A scalar, one value per node, or a ``(ny, nx)`` grid sampled at the nodes, as ``dtype``."""
        a = np.asarray(values)
        if a.ndim == 0:
            return np.full(self.n, a, dtype)
        if a.shape == self.shape:
            return np.ascontiguousarray(a.reshape(-1)[self.cell], dtype)
        if a.shape == (self.n,):
            return np.ascontiguousarray(a, dtype)
        raise ValueError(f"expected a scalar, {self.n} node values or a {self.shape} grid, not shape {a.shape}")

    def to_grid(self, values, fill=np.nan) -> np.ndarray:
        """Node values back on the ``(ny, nx)`` raster, ``fill`` outside the basins."""
        v = np.asarray(values)
        out = np.full(self.shape[0] * self.shape[1], fill, dtype=np.result_type(v.dtype, np.asarray(fill).dtype))
        out[self.cell] = v
        return out.reshape(self.shape)
