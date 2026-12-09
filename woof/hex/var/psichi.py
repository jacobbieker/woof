"""Stream function and velocity potential to winds on an MPAS mesh, and the adjoints.

Ports of MPAS-JEDI 4.0.1 ``mpasjedi_linvarcha_c2a_mod.F90``:

* step 1 (``psichi_to_uv_edge_step1``, line 727): psi at cells to vertices, kite-area weighted;
* step 2 (``psichi_to_uv_edge_step2``, line 756): edge-normal wind
  u_e = -(chi(c2) - chi(c1)) / dcEdge - (psi_v(v2) - psi_v(v1)) / dvEdge;
* step 3 (``psichi_to_uv_edge_step3``, line 782): MPAS's ``mpas_reconstruct_2d``
  (``mpas_vector_reconstruction.F:205``) from edge-normal wind to cell zonal/meridional wind;

and of MPAS-JEDI's cell-to-edge projection ``uv_cell_to_edges`` (``mpas4da_mod.F90:1713``), the
map ``add_incr`` uses for the edge wind increment.  Each has its exact adjoint; where MPAS-JEDI
writes one (``..._step1AD``..``step3AD``, ``mpas_reconstruct_2dAD``) the accumulation order is
its order, so the adjoint's roundings are MPAS-JEDI's too.

Arrays are (entity, level), float64.  On a limited-area mesh (``geometry.is_regional``) the
specified-zone entities (bdyMask == 7) are skipped as MPAS-JEDI skips them.
"""
from __future__ import annotations

import numpy as np

from .geometry import HexVarGeometry


def _levels(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a if a.ndim == 2 else a[:, None]


def _scatter_ordered(target: np.ndarray, index: np.ndarray, values: np.ndarray) -> None:
    """target[index[i]] += values[i] for i in order (np.add.at is sequential in index order)."""

    np.add.at(target, index, values)


def _active_vertices(geom: HexVarGeometry) -> np.ndarray:
    if geom.is_regional and geom.bdy_mask_vertex is not None:
        return np.nonzero(geom.bdy_mask_vertex != 7)[0]
    return np.arange(geom.n_vertices)


def _active_edges(geom: HexVarGeometry) -> np.ndarray:
    if geom.is_regional and geom.bdy_mask_edge is not None:
        return np.nonzero(geom.bdy_mask_edge != 7)[0]
    return np.arange(geom.n_edges)


# ---------------------------------------------------------------------------------------------
# step 1: psi at cells -> psi at vertices
# ---------------------------------------------------------------------------------------------
def step1(geom: HexVarGeometry, psi: np.ndarray) -> np.ndarray:
    psi = _levels(psi)
    out = np.zeros((geom.n_vertices, psi.shape[1]))
    verts = _active_vertices(geom)
    cov = geom["cellsOnVertex"][verts]
    kite = geom["kiteAreasOnVertex"][verts]
    acc = np.zeros((verts.size, psi.shape[1]))
    for j in range(cov.shape[1]):
        acc = acc + kite[:, j, None] * psi[cov[:, j]]
    out[verts] = acc / geom["areaTriangle"][verts, None]
    return out


def step1_ad(geom: HexVarGeometry, psi_v: np.ndarray) -> np.ndarray:
    psi_v = _levels(psi_v)
    verts = _active_vertices(geom)
    cov = geom["cellsOnVertex"][verts]
    kite = geom["kiteAreasOnVertex"][verts]
    scaled = psi_v[verts] / geom["areaTriangle"][verts, None]
    out = np.zeros((geom.n_cells, psi_v.shape[1]))
    # Fortran order: vertex by vertex, j = 1..vertexDegree within each vertex
    index = cov.reshape(-1)
    values = (kite[:, :, None] * scaled[:, None, :]).reshape(-1, psi_v.shape[1])
    _scatter_ordered(out, index, values)
    return out


# ---------------------------------------------------------------------------------------------
# step 2: psi at vertices, chi at cells -> edge-normal wind
# ---------------------------------------------------------------------------------------------
def step2(geom: HexVarGeometry, psi_v: np.ndarray, chi: np.ndarray) -> np.ndarray:
    psi_v, chi = _levels(psi_v), _levels(chi)
    out = np.zeros((geom.n_edges, chi.shape[1]))
    edges = _active_edges(geom)
    coe = geom["cellsOnEdge"][edges]
    voe = geom["verticesOnEdge"][edges]
    dc = geom["dcEdge"][edges, None]
    dv = geom["dvEdge"][edges, None]
    out[edges] = (0.0 - (chi[coe[:, 1]] - chi[coe[:, 0]]) / dc) - (psi_v[voe[:, 1]] - psi_v[voe[:, 0]]) / dv
    return out


def step2_ad(geom: HexVarGeometry, u_edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (psi_v, chi) adjoints."""

    u_edge = _levels(u_edge)
    nlev = u_edge.shape[1]
    edges = _active_edges(geom)
    coe = geom["cellsOnEdge"][edges]
    voe = geom["verticesOnEdge"][edges]
    by_dc = u_edge[edges] / geom["dcEdge"][edges, None]
    by_dv = u_edge[edges] / geom["dvEdge"][edges, None]
    chi = np.zeros((geom.n_cells, nlev))
    psi_v = np.zeros((geom.n_vertices, nlev))
    # per edge, in order: chi(c2) -= ., chi(c1) += ., psi_v(v2) -= ., psi_v(v1) += .
    _scatter_ordered(chi, np.stack([coe[:, 1], coe[:, 0]], axis=1).reshape(-1),
                     np.stack([-by_dc, by_dc], axis=1).reshape(-1, nlev))
    _scatter_ordered(psi_v, np.stack([voe[:, 1], voe[:, 0]], axis=1).reshape(-1),
                     np.stack([-by_dv, by_dv], axis=1).reshape(-1, nlev))
    return psi_v, chi


# ---------------------------------------------------------------------------------------------
# step 3: edge-normal wind -> cell zonal/meridional wind (mpas_reconstruct_2d)
# ---------------------------------------------------------------------------------------------
def _trig(geom: HexVarGeometry) -> tuple[np.ndarray, ...]:
    lat, lon = geom["latCell"], geom["lonCell"]
    return np.cos(lat), np.sin(lat), np.cos(lon), np.sin(lon)


def reconstruct(geom: HexVarGeometry, u_edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``mpas_reconstruct_2d``: (zonal, meridional) at cells from edge-normal wind."""

    u_edge = _levels(u_edge)
    coeffs = geom.coeffs_reconstruct
    counts = geom["nEdgesOnCell"]
    eoc = geom["edgesOnCell"]
    nlev = u_edge.shape[1]
    rx = np.zeros((geom.n_cells, nlev))
    ry = np.zeros((geom.n_cells, nlev))
    rz = np.zeros((geom.n_cells, nlev))
    for i in range(eoc.shape[1]):
        live = counts > i
        cells = np.nonzero(live)[0]
        ue = u_edge[eoc[cells, i]]
        rx[cells] = rx[cells] + coeffs[cells, i, 0, None] * ue
        ry[cells] = ry[cells] + coeffs[cells, i, 1, None] * ue
        rz[cells] = rz[cells] + coeffs[cells, i, 2, None] * ue
    if not geom.on_a_sphere:
        return rx, ry
    clat, slat, clon, slon = (t[:, None] for t in _trig(geom))
    zonal = -rx * slon + ry * clon
    merid = -(rx * clon + ry * slon) * slat + rz * clat
    return zonal, merid


def reconstruct_ad(geom: HexVarGeometry, zonal: np.ndarray, merid: np.ndarray) -> np.ndarray:
    """``mpas_reconstruct_2dAD`` (``mpasjedi_linvarcha_c2a_mod.F90:428``): edge-normal adjoint."""

    zonal, merid = _levels(zonal), _levels(merid)
    nlev = zonal.shape[1]
    if geom.on_a_sphere:
        clat, slat, clon, slon = (t[:, None] for t in _trig(geom))
        rx = (0.0 - clon * slat * merid) - slon * zonal
        ry = (0.0 - slon * slat * merid) + clon * zonal
        rz = 0.0 + clat * merid
    else:
        rx = 0.0 + zonal
        ry = 0.0 + merid
        rz = np.zeros_like(zonal)
    coeffs = geom.coeffs_reconstruct
    counts = geom["nEdgesOnCell"]
    eoc = geom["edgesOnCell"]
    cells, slots = np.nonzero(np.arange(eoc.shape[1])[None, :] < counts[:, None])   # row-major: cell, then slot
    c = coeffs[cells, slots]
    values = c[:, 0, None] * rx[cells] + c[:, 1, None] * ry[cells] + c[:, 2, None] * rz[cells]
    out = np.zeros((geom.n_edges, nlev))
    _scatter_ordered(out, eoc[cells, slots], values)
    return out


def _zero_specified_cells(geom: HexVarGeometry, *arrays: np.ndarray) -> None:
    if geom.is_regional and geom.bdy_mask_cell is not None:
        spec = geom.bdy_mask_cell == 7
        for a in arrays:
            a[spec] = 0.0


def step3(geom: HexVarGeometry, u_edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zonal, merid = reconstruct(geom, u_edge)
    _zero_specified_cells(geom, zonal, merid)
    return zonal, merid


def step3_ad(geom: HexVarGeometry, zonal: np.ndarray, merid: np.ndarray) -> np.ndarray:
    zonal, merid = _levels(zonal).copy(), _levels(merid).copy()
    _zero_specified_cells(geom, zonal, merid)
    return reconstruct_ad(geom, zonal, merid)


# ---------------------------------------------------------------------------------------------
# the composite (Control2Analysis's psi/chi part) and its adjoint
# ---------------------------------------------------------------------------------------------
def psichi_to_uv(geom: HexVarGeometry, psi: np.ndarray, chi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return step3(geom, step2(geom, step1(geom, psi), chi))


def psichi_to_uv_ad(geom: HexVarGeometry, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (psi, chi) adjoints of :func:`psichi_to_uv`."""

    u_edge = step3_ad(geom, u, v)
    psi_v, chi = step2_ad(geom, u_edge)
    return step1_ad(geom, psi_v), chi


# ---------------------------------------------------------------------------------------------
# cell winds -> edge-normal wind (mpas4da_mod uv_cell_to_edges), the add_incr projection
# ---------------------------------------------------------------------------------------------
def _east_north(geom: HexVarGeometry) -> tuple[np.ndarray, np.ndarray]:
    lat, lon = geom["latCell"], geom["lonCell"]
    if not geom.on_a_sphere:      # a planar mesh's reconstructed winds are Cartesian x and y
        ones, zeros = np.ones_like(lat), np.zeros_like(lat)
        return np.stack([ones, zeros, zeros], axis=1), np.stack([zeros, ones, zeros], axis=1)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=1)
    north = np.stack([-np.cos(lon) * np.sin(lat), -np.sin(lon) * np.sin(lat), np.cos(lat)], axis=1)

    def r3_normalize(a):  # mpas4da_mod r3_normalize: a * (1/sqrt(a1**2 + a2**2 + a3**2))
        mi = 1.0 / np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2 + a[:, 2] ** 2)
        return a * mi[:, None]

    return r3_normalize(east), r3_normalize(north)


def _cell_edge_projection(geom: HexVarGeometry) -> tuple[np.ndarray, ...]:
    """(cells, edges, n.east, n.north) for every (cell, slot), cell-major as the Fortran loop."""

    if "uv2edge" not in geom.derived:
        east, north = _east_north(geom)
        n = geom.edge_normal_vectors
        counts = geom["nEdgesOnCell"]
        eoc = geom["edgesOnCell"]
        cells, slots = np.nonzero(np.arange(eoc.shape[1])[None, :] < counts[:, None])
        edges = eoc[cells, slots]
        ne = n[edges, 0] * east[cells, 0] + n[edges, 1] * east[cells, 1] + n[edges, 2] * east[cells, 2]
        nn = n[edges, 0] * north[cells, 0] + n[edges, 1] * north[cells, 1] + n[edges, 2] * north[cells, 2]
        geom.derived["uv2edge"] = (cells, edges, ne, nn)
    return geom.derived["uv2edge"]


def uv_cell_to_edges(geom: HexVarGeometry, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """du(e) += 0.5*u(c)*(n_e . east_c) + 0.5*v(c)*(n_e . north_c) over the cells of each edge.

    Every edge, cell by cell in Fortran order, receives ``(acc + 0.5*u*ne) + 0.5*v*nn``."""

    u, v = _levels(u), _levels(v)
    cells, edges, ne, nn = _cell_edge_projection(geom)
    out = np.zeros((geom.n_edges, u.shape[1]))
    # each edge appears once per adjacent cell; process the occurrences in loop order, one
    # occurrence rank at a time, so each addition is the Fortran one
    order = np.argsort(edges, kind="stable")
    rank = np.empty_like(order)
    sorted_edges = edges[order]
    start = np.r_[0, np.nonzero(np.diff(sorted_edges))[0] + 1]
    occurrence = np.arange(order.size) - np.repeat(start, np.diff(np.r_[start, order.size]))
    rank[order] = occurrence
    for r in range(int(occurrence.max()) + 1 if occurrence.size else 0):
        sel = np.nonzero(rank == r)[0]
        e, c = edges[sel], cells[sel]
        out[e] = (out[e] + (0.5 * u[c]) * ne[sel, None]) + (0.5 * v[c]) * nn[sel, None]
    return out


def uv_cell_to_edges_ad(geom: HexVarGeometry, du: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Adjoint of :func:`uv_cell_to_edges`: (u, v) at cells."""

    du = _levels(du)
    cells, edges, ne, nn = _cell_edge_projection(geom)
    u = np.zeros((geom.n_cells, du.shape[1]))
    v = np.zeros((geom.n_cells, du.shape[1]))
    _scatter_ordered(u, cells, 0.5 * du[edges] * ne[:, None])
    _scatter_ordered(v, cells, 0.5 * du[edges] * nn[:, None])
    return u, v
