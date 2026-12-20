"""A doubly periodic planar hexagonal MPAS mesh (``mpas_tools.planar_hex``'s layout), for idealised ocean cases.

:func:`planar_hex` lays ``nx`` x ``ny`` regular hexagons of centre spacing ``dc`` on a doubly periodic
plane, as MPAS-Tools' ``make_planar_hex_mesh(nx, ny, dc, nonperiodic_x=False, nonperiodic_y=False)``
lays them (the compass meshes of the C6 standard cases): row ``j`` sits at ``y = dc sqrt(3)/2 (j + 1)``,
its cell ``i`` at ``x = dc (i + 1/2)`` in an even row and ``dc (i + 1)`` in an odd one, cell ``j nx + i``.
The arrays are the MPAS mesh's, 1-based, so :func:`woof.hex.mpas_ocean.cull_v842.cull_mesh` takes them as
they come; the edges and vertices are numbered by their own rule (not MPAS-Tools'), so a mesh built here
equals a compass mesh in its geometry and stencils, not in its edge and vertex order.

Conventions (MPAS's; ``tests/test_mpas_ocean_straits.py`` checks them against the compass lock exchange's
mesh):

- a cell's neighbours go counter-clockwise from the south-west (MPAS-Tools' start); ``edgesOnCell(k)`` lies across from
  ``cellsOnCell(k)`` and joins ``verticesOnCell(k-1)`` and ``verticesOnCell(k)``;
- an edge's normal points from ``cellsOnEdge(1)`` to ``cellsOnEdge(2)`` (``angleEdge`` its angle from x),
  and ``cellsOnEdge(1)`` lies to the left of ``verticesOnEdge(1)`` -> ``verticesOnEdge(2)``;
- ``cellsOnVertex`` and ``edgesOnVertex`` go counter-clockwise round the vertex, ``edgesOnVertex(k)``
  between ``cellsOnVertex(k-1)`` and ``cellsOnVertex(k)``;
- ``weightsOnEdge`` are Thuburn et al. (2009)'s, formed as MPAS-Tools forms them (the kite areas from the
  first cell walking counter-clockwise).

Every position is ``dc`` times a closed form (no libm trigonometry), so the words are the same on every
host.  The vertex positions are wrapped into the periodic box; an edge sits at its owning cell's centre
plus half a spacing (outside the box on its east and north sides), as MPAS-Tools places it.
"""
from __future__ import annotations

import math

import numpy as np

_R3 = math.sqrt(3.0)


def _neighbours(i: int, j: int, nx: int, ny: int) -> list[tuple[int, int]]:
    """The six neighbours (i, j) of cell (i, j), counter-clockwise from the east."""
    odd = j % 2
    up, down = (j + 1) % ny, (j - 1) % ny
    # an odd row is shifted half a cell east of an even one
    ne = i + odd
    nw = ne - 1
    return [((i + 1) % nx, j), (ne % nx, up), (nw % nx, up), ((i - 1) % nx, j), (nw % nx, down), (ne % nx, down)]


def planar_hex(nx: int, ny: int, dc: float) -> tuple[dict, dict]:
    """``(variables, attributes)`` of the doubly periodic mesh: the culler's input variables
    (:data:`woof.hex.mpas_ocean.cull_v842.INPUT_VARIABLES`, ``cullCell`` all 0) and the global
    attributes (a periodic plane).  ``ny`` must be even and ``nx``, ``ny`` at least 3."""
    if ny % 2 or nx < 3 or ny < 4:
        raise ValueError(f"planar_hex needs an even ny >= 4 and nx >= 3 (got nx={nx}, ny={ny})")
    dc = float(dc)
    n_cells = nx * ny
    dy = dc * _R3 / 2.0
    x_period, y_period = nx * dc, ny * dy
    j_of, i_of = np.divmod(np.arange(n_cells), nx)
    x_cell = dc * (i_of + 0.5 + 0.5 * (j_of % 2))
    y_cell = dy * (j_of + 1.0)

    def cell(i, j):
        return j * nx + i

    coc = np.zeros((n_cells, 6), np.int64)
    for c in range(n_cells):
        coc[c] = [cell(a, b) for a, b in _neighbours(int(i_of[c]), int(j_of[c]), nx, ny)]
    # the hexagon's corner k + 1/2 (between neighbours k and k+1) at angle 30 + 60k degrees, radius dc/sqrt(3)
    corner = dc * np.array([(0.5, 0.5 / _R3), (0.0, 1.0 / _R3), (-0.5, 0.5 / _R3), (-0.5, -0.5 / _R3),
                            (0.0, -1.0 / _R3), (0.5, -0.5 / _R3)])
    # the edge to neighbour k: its normal's angle (60k degrees) as (cos, sin)
    normal = np.array([(1.0, 0.0), (0.5, _R3 / 2.0), (-0.5, _R3 / 2.0), (-1.0, 0.0), (-0.5, -_R3 / 2.0),
                       (0.5, -_R3 / 2.0)])
    angle = [0.0, math.pi / 3.0, 2.0 * math.pi / 3.0]

    # vertices: corner k of a cell is shared with neighbours k and k+1; a cell owns its corners 0 (30
    # degrees) and 1 (90 degrees); every other corner is a neighbour's corner 0 or 1
    vertex_key: dict[tuple[int, int, int], int] = {}
    positions = []
    voc = np.zeros((n_cells, 6), np.int64)  # verticesOnCell(k) = corner k-1 (between neighbours k-1 and k)
    for c in range(n_cells):
        for k in (0, 1):
            key = tuple(sorted((c, int(coc[c, k]), int(coc[c, (k + 1) % 6]))))
            vertex_key[key] = len(positions)
            positions.append((x_cell[c] + corner[k, 0], y_cell[c] + corner[k, 1]))
    for c in range(n_cells):
        for k in range(6):
            key = tuple(sorted((c, int(coc[c, k]), int(coc[c, (k + 1) % 6]))))
            voc[c, (k + 1) % 6] = vertex_key[key]
    n_vertices = len(positions)
    if n_vertices != 2 * n_cells:
        raise AssertionError(f"planar_hex: {n_vertices} vertices for {n_cells} cells")
    xy_vertex = np.array(positions)

    # edges: a cell owns its edges to neighbours 0, 1, 2 (east, north-east, north-west)
    edge_of: dict[tuple[int, int], int] = {}
    coe, voe, x_edge, y_edge, angle_edge = [], [], [], [], []
    for c in range(n_cells):
        for k in range(3):
            other = int(coc[c, k])
            edge_of[(c, other)] = edge_of[(other, c)] = len(coe)
            coe.append((c, other))
            voe.append((int(voc[c, k]), int(voc[c, (k + 1) % 6])))
            x_edge.append(x_cell[c] + 0.5 * dc * normal[k, 0])
            y_edge.append(y_cell[c] + 0.5 * dc * normal[k, 1])
            angle_edge.append(angle[k])
    n_edges = len(coe)
    coe, voe = np.array(coe, np.int64), np.array(voe, np.int64)
    eoc = np.array([[edge_of[(c, int(coc[c, k]))] for k in range(6)] for c in range(n_cells)], np.int64)

    # round a vertex: corner k of cell c lies between c and its neighbours k and k+1, which go
    # counter-clockwise round the vertex in that order (c, neighbour k, neighbour k+1)
    cov = np.zeros((n_vertices, 3), np.int64)
    eov = np.zeros((n_vertices, 3), np.int64)
    for c in range(n_cells):
        for k in (0, 1):
            a, b = int(coc[c, k]), int(coc[c, (k + 1) % 6])
            v = vertex_key[tuple(sorted((c, a, b)))]
            cov[v] = (c, a, b)
            # edgesOnVertex(k) lies between cellsOnVertex(k-1) and cellsOnVertex(k)
            eov[v] = (edge_of[(b, c)], edge_of[(c, a)], edge_of[(a, b)])

    area_cell = np.full(n_cells, dc * dc * _R3 / 2.0)
    kite = np.full((n_vertices, 3), dc * dc * _R3 / 12.0)
    area_triangle = np.full(n_vertices, dc * dc * _R3 / 4.0)
    dv_edge = np.full(n_edges, dc / _R3)
    dc_edge = np.full(n_edges, dc)

    # Thuburn et al. (2009) weights, as MPAS-Tools forms them
    woe = np.zeros((n_edges, 12))
    eoe = np.zeros((n_edges, 12), np.int64)
    neoe = np.zeros(n_edges, np.int64)
    for e in range(n_edges):
        n = 0
        for side, sign in ((0, 1.0), (1, -1.0)):
            c = int(coe[e, side])
            j = int(np.flatnonzero(eoc[c] == e)[0])
            r = 0.0
            for step in range(1, 6):
                jj = (j + step) % 6
                other = int(eoc[c, jj])
                vertex = int(voc[c, jj])
                r += kite[vertex, int(np.flatnonzero(cov[vertex] == c)[0])] / area_cell[c]
                out = 1.0 if coe[other, 0] == c else -1.0
                woe[e, n] = sign * out * (0.5 - r) * dv_edge[other] / dc_edge[e]
                eoe[e, n] = other
                n += 1
        neoe[e] = n

    # MPAS-Tools' cell order starts at the south-west neighbour (counter-clockwise all the same)
    coc, eoc = (np.roll(a, -4, axis=1) for a in (coc, eoc))
    # and its verticesOnCell(k) is the vertex between edgesOnCell(k) and edgesOnCell(k+1)
    voc = np.roll(voc, -5, axis=1)
    zeros_c, zeros_e, zeros_v = np.zeros(n_cells), np.zeros(n_edges), np.zeros(n_vertices)
    variables = {
        "areaCell": area_cell, "cullCell": np.zeros(n_cells, np.int32),
        "cellsOnVertex": (cov + 1).astype(np.int32), "verticesOnEdge": (voe + 1).astype(np.int32),
        "cellsOnEdge": (coe + 1).astype(np.int32),
        "xCell": x_cell, "yCell": y_cell, "zCell": zeros_c, "latCell": zeros_c, "lonCell": zeros_c,
        "xEdge": np.array(x_edge), "yEdge": np.array(y_edge),
        "zEdge": zeros_e, "latEdge": zeros_e, "lonEdge": zeros_e,
        "xVertex": np.mod(xy_vertex[:, 0], x_period), "yVertex": np.mod(xy_vertex[:, 1], y_period),
        "zVertex": zeros_v, "latVertex": zeros_v, "lonVertex": zeros_v,
        "edgesOnCell": (eoc + 1).astype(np.int32), "nEdgesOnCell": np.full(n_cells, 6, np.int32),
        "cellsOnCell": (coc + 1).astype(np.int32), "verticesOnCell": (voc + 1).astype(np.int32),
        "meshDensity": np.ones(n_cells),
        "nEdgesOnEdge": neoe.astype(np.int32),
        "edgesOnEdge": np.where(np.arange(12)[None, :] < neoe[:, None], eoe + 1, 0).astype(np.int32),
        "weightsOnEdge": woe, "dvEdge": dv_edge, "dcEdge": dc_edge, "angleEdge": np.array(angle_edge),
        "edgesOnVertex": (eov + 1).astype(np.int32), "kiteAreasOnVertex": kite, "areaTriangle": area_triangle,
    }
    attributes = {"on_a_sphere": "NO", "sphere_radius": 0.0, "is_periodic": "YES", "x_period": x_period,
                  "y_period": y_period, "mesh_spec": "1.0", "history": f"woof planar_hex({nx}, {ny}, {dc})",
                  "file_id": "woofplanar", "parent_id": ""}
    return variables, attributes


__all__ = ["planar_hex"]
