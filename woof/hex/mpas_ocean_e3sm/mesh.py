"""E3SM v3.2.0's ocn_meshCreate: the mesh fields it derives, on the host.

``ocn_meshCreate`` (mpas_ocn_mesh.F:195-666) rederives, from the
connectivity and the column extents, every field below and writes the
integer ones back to the mesh pool: the minimum and maximum levels of
edges and vertices (ocn_meshMinMaxLevel), the edge, cell and vertex masks
and boundary flags, the edge signs and the kite index (ocn_meshSignIndexFields),
the del2/del4 mesh scaling (ocn_meshScaling: ones, the reference cell
width's, or the mesh density's), the reference vertical profile and the
vertical coordinate's movement weights (ocn_meshVertCoordInit), and the
dummy cell's area (-1e34).  v8.4.2 takes these from the mesh file and its
init routines; E3SM's forward step starts from E3SM's.  Integer work and
assignments, except refLayerThickness and refZMid (one subtraction, one
halving), the reference-width scaling (correctly rounded operations) and
the tapered weights (refused: not needed by the cases).

Arrays are C order as the oracle stream holds them: a Fortran
``x(k, iCell)`` is ``x[iCell - 1, k - 1]``, the last row the dummy entry.
"""
from __future__ import annotations

import numpy as np

from woof.hex.errors import ConfigurationRefusal

#: the dummy cell's area ocn_meshCreate sets (mpas_ocn_mesh.F:657)
DUMMY_AREA = -1.0e34


def min_max_levels(*, min_level_cell, max_level_cell, cells_on_edge, cells_on_vertex, n_levels: int) -> dict:
    """ocn_meshMinMaxLevel's levels and masks.  An empty column (maxLevelCell
    0, the dummy cell among them) counts as nVertLevels+1 in the "top"
    minima and as 1 in the "bottom" maxima, and ends with minLevelCell 1."""
    nc1, ne1, nv1 = len(max_level_cell), len(cells_on_edge), len(cells_on_vertex)
    nc, ne, nv = nc1 - 1, ne1 - 1, nv1 - 1
    mlc = np.asarray(max_level_cell, np.int32)
    empty = mlc == 0
    min_cell = np.where(empty, 1, np.asarray(min_level_cell, np.int32)).astype(np.int32)
    min_top = np.where(empty, n_levels + 1, min_cell).astype(np.int32)
    coe, cov = np.asarray(cells_on_edge) - 1, np.asarray(cells_on_vertex) - 1

    def per_edge(values, pick):
        out = np.zeros(ne1, np.int32)
        out[:ne] = pick(values[coe[:ne, 0]], values[coe[:ne, 1]])
        return out

    def per_vertex(values, pick):
        out = np.zeros(nv1, np.int32)
        out[:nv] = pick(values[cov[:nv]], axis=1)
        return out

    out = {"minLevelCell": min_cell,
           "minLevelEdgeTop": per_edge(min_top, np.minimum), "minLevelEdgeBot": per_edge(min_cell, np.maximum),
           "minLevelVertexBot": per_vertex(min_cell, np.max), "minLevelVertexTop": per_vertex(min_top, np.min),
           "maxLevelEdgeTop": per_edge(mlc, np.minimum), "maxLevelEdgeBot": per_edge(mlc, np.maximum),
           "maxLevelVertexBot": per_vertex(mlc, np.max), "maxLevelVertexTop": per_vertex(mlc, np.min)}
    k = np.arange(1, n_levels + 1)[None, :]
    edge_mask = np.zeros((ne1, n_levels), np.int32)
    edge_mask[:ne] = (k >= out["minLevelEdgeBot"][:ne, None]) & (k <= out["maxLevelEdgeTop"][:ne, None])
    boundary_edge = (1 - edge_mask).astype(np.int32)
    boundary_cell = np.zeros((nc1, n_levels), np.int32)
    for e in range(ne):
        hit = boundary_edge[e] == 1
        boundary_cell[coe[e, 0], hit] = 1
        boundary_cell[coe[e, 1], hit] = 1
    cell_mask = np.zeros((nc1, n_levels), np.int32)
    cell_mask[:nc] = (k >= min_cell[:nc, None]) & (k <= mlc[:nc, None])
    vertex_mask = np.zeros((nv1, n_levels), np.int32)
    vertex_mask[:nv] = (k >= out["minLevelVertexTop"][:nv, None]) & (k <= out["maxLevelVertexBot"][:nv, None])
    out.update(edgeMask=edge_mask, boundaryEdge=boundary_edge, boundaryCell=boundary_cell, cellMask=cell_mask,
               vertexMask=vertex_mask, boundaryVertex=np.zeros((nv1, n_levels), np.int32))
    return out


def boundary_vertices(levels: dict, vertices_on_edge) -> None:
    """The boundary flags' vertex half (ocn_meshMinMaxLevel's edge loop)."""
    boundary_edge = levels["boundaryEdge"]
    voe = np.asarray(vertices_on_edge) - 1
    bv = levels["boundaryVertex"]
    for e in range(len(voe) - 1):
        hit = boundary_edge[e] == 1
        bv[voe[e, 0], hit] = 1
        bv[voe[e, 1], hit] = 1


def sign_index_fields(*, n_edges_on_cell, edges_on_cell, vertices_on_cell, cells_on_edge, cells_on_vertex,
                      edges_on_vertex, vertices_on_edge) -> dict:
    """ocn_meshSignIndexFields: edgeSignOnCell, edgeSignOnVertex, kiteIndexOnCell
    (the last vertex slot naming the cell; 0 where none does)."""
    nc1, me = np.shape(edges_on_cell)
    nv1, vd = np.shape(edges_on_vertex)
    sign_cell = np.zeros((nc1, me), np.int32)
    kite = np.zeros((nc1, me), np.int32)
    for c in range(nc1 - 1):
        for i in range(int(n_edges_on_cell[c])):
            e = int(edges_on_cell[c, i]) - 1
            v = int(vertices_on_cell[c, i]) - 1
            sign_cell[c, i] = -1 if c + 1 == int(cells_on_edge[e, 0]) else 1
            for j in range(vd):
                if int(cells_on_vertex[v, j]) == c + 1:
                    kite[c, i] = j + 1
    sign_vertex = np.zeros((nv1, vd), np.int32)
    for v in range(nv1 - 1):
        for i in range(vd):
            e = int(edges_on_vertex[v, i]) - 1
            sign_vertex[v, i] = -1 if v + 1 == int(vertices_on_edge[e, 0]) else 1
    return {"edgeSignOnCell": sign_cell, "edgeSignOnVertex": sign_vertex, "kiteIndexOnCell": kite}


def vert_coord(ref_bottom_depth, configs: dict, real=np.float64) -> dict:
    """ocn_meshVertCoordInit's reference profile and movement weights."""
    rbd = np.asarray(ref_bottom_depth, real)
    nl = len(rbd)
    top = np.zeros(nl + 1, real)
    top[1:] = rbd
    thick = (rbd - top[:nl]).astype(real)
    zmid = (-top[:nl] - thick / real(2.0)).astype(real)
    movement = configs["config_vert_coord_movement"].strip()
    if movement == "fixed":
        weights = np.zeros(nl, real)
        weights[0] = 1.0
    elif movement == "uniform_stretching":
        weights = np.ones(nl, real)
    else:
        raise ConfigurationRefusal(knob="config_vert_coord_movement", value=movement,
                                   reason="the E3SM mesh init carries 'fixed' and 'uniform_stretching'",
                                   declaration="config_vert_coord_movement = 'uniform_stretching' | 'fixed'")
    return {"refBottomDepthTopOfCell": top, "refLayerThickness": thick, "refZMid": zmid,
            "vertCoordMovementWeights": weights}


#: the word x86's sqrt gives a negative argument (the default quiet NaN, sign
#: set): E3SM's oracle builds' word, held on every host (numpy on ARM gives
#: the positive one)
X86_DEFAULT_NAN = np.uint64(0xFFF8000000000000).view(np.float64)


def max_mesh_density(mesh_density, configs: dict) -> float:
    """``config_maxMeshDensity`` as ocn_meshCreate settles it (mpas_ocn_mesh.F:518-523): its
    own value when not negative, else ``maxval(meshDensity)`` over the whole array as
    allocated (the dummy cell's word among them; a maximum is exact in any order, so the
    device's reduction is the oracle's word)."""
    value = float(configs.get("config_maxMeshDensity", -1.0))
    if value < 0.0:
        import cupy as cp
        value = float(cp.max(cp.asarray(mesh_density, dtype=cp.float64)))
    return value


def _density_scaling(del2, del4, mesh_density, cells_on_edge, max_density: float) -> None:
    """The mesh-density form of ocn_meshScaling (mpas_ocn_mesh.F:1808-1818) on edges
    1..nEdgesAll, in place: ``1/(avg/max)**(1/4)`` and ``1/(avg/max)**(3/4)`` with
    ``avg = (meshDensity(cell1) + meshDensity(cell2))/2``.  v8.4.2's
    ``ocn_init_routines_compute_mesh_scaling`` spells the same operations in the same order
    (its ``meshScaling``, which E3SM does not keep, goes to scratch), so this is that
    routine's device kernel (glibc's binary64 ``pow``, Arm optimized-routines)."""
    import cupy as cp
    from woof.hex.mpas_ocean import init_v842

    if np.asarray(del2).dtype != np.float64 or np.asarray(del4).dtype != np.float64:
        raise ValueError("the mesh-density scaling is held at r8 only")
    n_edges = len(del2) - 1
    d2 = cp.asarray(np.ascontiguousarray(del2, np.float64))
    d4 = cp.asarray(np.ascontiguousarray(del4, np.float64))
    scratch = cp.empty_like(d2)
    density = cp.asarray(np.ascontiguousarray(mesh_density, np.float64))
    coe = cp.asarray(np.ascontiguousarray(cells_on_edge, np.int32))
    init_v842._launch("r8", "ocn_init_mesh_scaling_v842", n_edges, (
        d2, d4, scratch, density, coe, np.int32(n_edges), np.float64(max_density)))
    del2[:-1] = cp.asnumpy(d2)[:-1]
    del4[:-1] = cp.asnumpy(d4)[:-1]


def mesh_scaling(scaling_del2, scaling_del4, configs: dict, *, area_cell=None, cells_on_edge=None,
                 mesh_density=None) -> dict:
    """ocn_meshScaling (mpas_ocn_mesh.F:1765-1828) on edges 1..nEdgesAll (the
    dummy edge keeps its words).  Without config_hmix_scaleWithMesh: ones.
    With it and config_hmix_use_ref_cell_width: the effective cell width
    ``2*sqrt((areaCell(cell1)+areaCell(cell2))/2/pi)`` (pi is
    ``ocn_constants``' SHR_CONST_PI) over config_hmix_ref_cell_width, cubed
    for del4 (``x**3`` is libgcc's ``__powidf2``, ``x*(x*x)``).  ``areaCell``
    is read as it stands before ocn_meshCreate writes the dummy cell's area,
    so an edge on the dummy cell takes that word (a negative one gives a NaN,
    :data:`X86_DEFAULT_NAN`; such an edge has no levels, so no tendency reads
    it).  Without the reference width: the mesh-density form
    (:func:`_density_scaling`, on the device) against :func:`max_mesh_density`;
    an edge on the dummy cell reads the dummy cell's ``meshDensity`` word."""
    del2, del4 = np.array(scaling_del2), np.array(scaling_del4)
    if not configs.get("config_hmix_scaleWithMesh", False):
        del2[:-1] = 1.0
        del4[:-1] = 1.0
        return {"meshScalingDel2": del2, "meshScalingDel4": del4}
    if not configs.get("config_hmix_use_ref_cell_width", False):
        if mesh_density is None:
            raise ValueError("the mesh-density scaling needs meshDensity")
        _density_scaling(del2, del4, mesh_density, cells_on_edge, max_mesh_density(mesh_density, configs))
        return {"meshScalingDel2": del2, "meshScalingDel4": del4}
    ref = float(configs["config_hmix_ref_cell_width"])
    if not ref > 0.0:
        raise ConfigurationRefusal(knob="config_hmix_ref_cell_width", value=ref,
                                   reason="the reference cell width divides the scaling",
                                   declaration="config_hmix_ref_cell_width > 0")
    area = np.asarray(area_cell, np.float64)
    coe = np.asarray(cells_on_edge)[:-1] - 1
    pi = np.float64(3.14159265358979323846)  # ocn_constants' pi (SHR_CONST_PI)
    with np.errstate(invalid="ignore"):
        width = np.float64(2.0) * np.sqrt((area[coe[:, 0]] + area[coe[:, 1]]) / np.float64(2.0) / pi)
        ratio = width / np.float64(ref)
        cube = ratio * (ratio * ratio)
    del2[:-1] = np.where(np.isnan(ratio), X86_DEFAULT_NAN, ratio)
    del4[:-1] = np.where(np.isnan(cube), X86_DEFAULT_NAN, cube)
    return {"meshScalingDel2": del2, "meshScalingDel4": del4}


def mesh_create(mesh: dict, vertical_mesh: dict, configs: dict, n_levels: int) -> None:
    """Every word ocn_meshCreate writes to the pools, in place."""
    levels = min_max_levels(min_level_cell=mesh["minLevelCell"], max_level_cell=mesh["maxLevelCell"],
                            cells_on_edge=mesh["cellsOnEdge"], cells_on_vertex=mesh["cellsOnVertex"],
                            n_levels=n_levels)
    boundary_vertices(levels, mesh["verticesOnEdge"])
    signs = sign_index_fields(
        n_edges_on_cell=mesh["nEdgesOnCell"], edges_on_cell=mesh["edgesOnCell"],
        vertices_on_cell=mesh["verticesOnCell"], cells_on_edge=mesh["cellsOnEdge"],
        cells_on_vertex=mesh["cellsOnVertex"], edges_on_vertex=mesh["edgesOnVertex"],
        vertices_on_edge=mesh["verticesOnEdge"])
    real = np.asarray(mesh["refBottomDepth"]).dtype.type
    vert = vert_coord(mesh["refBottomDepth"], configs, real)
    mesh.update(levels)
    mesh.update(signs)
    mesh.update(mesh_scaling(mesh["meshScalingDel2"], mesh["meshScalingDel4"], configs,
                             area_cell=mesh["areaCell"], cells_on_edge=mesh["cellsOnEdge"],
                             mesh_density=mesh.get("meshDensity")))
    mesh["refBottomDepthTopOfCell"] = vert["refBottomDepthTopOfCell"]
    mesh["vertCoordMovementWeights"] = vert["vertCoordMovementWeights"]
    vertical_mesh["refLayerThickness"], vertical_mesh["refZMid"] = vert["refLayerThickness"], vert["refZMid"]
    area = np.array(mesh["areaCell"])
    area[-1] = DUMMY_AREA
    mesh["areaCell"] = area
