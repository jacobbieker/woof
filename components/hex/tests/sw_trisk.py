"""Test-only shallow-water TRiSK stepper over MPAS operator tables (G6 i-iii).

Needs: an MPAS grid file (unit sphere, e.g. from rw_mpas_mesh); numpy or the woof backend xp.
Papers: Thuburn et al. 2009 (JCP 228, 8321); Ringler et al. 2010 (JCP 229, 3065);
Williamson et al. 1992 (JCP 102, 211), case 2.
Conventions: u_e along cellsOnEdge[0] -> [1]; tangent t = k x n runs verticesOnEdge[0] -> [1];
stored weightsOnEdge folds in dvEdge[e'] / dcEdge[e], so u_t = sum_e' w u_e'.
"""

from __future__ import annotations

import os

import numpy as np

EARTH_RADIUS_M = 6_371_229.0
OMEGA = 7.292e-5
GRAVITY = 9.80616


def get_xp():
    """Array module: woof backend when WOOF_BACKEND is set, else numpy."""
    if os.environ.get("WOOF_BACKEND"):
        from woof.backend import array_module

        return array_module()
    return np


def to_host(a):
    """Host numpy copy of an xp array."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


def load_mesh(path, radius=EARTH_RADIUS_M, xp=None):
    """Operator tables of a grid file, 0-based, dense padded, scaled to `radius`.

    Args: path of the grid; radius in m. Returns: dict of xp arrays and sizes.
    """
    import netCDF4

    xp = xp or get_xp()
    with netCDF4.Dataset(str(path)) as ds:
        g = {k: np.asarray(ds.variables[k][:]) for k in ds.variables}
    nc, ne, nv = (g[k].shape[0] for k in ("xCell", "xEdge", "xVertex"))
    cells_on_edge = g["cellsOnEdge"].astype(np.int64) - 1
    verts_on_edge = g["verticesOnEdge"].astype(np.int64) - 1
    me = g["edgesOnCell"].shape[1]
    n_eoc = g["nEdgesOnCell"].astype(np.int64)
    cmask = np.arange(me)[None, :] < n_eoc[:, None]
    eoc = np.where(cmask, g["edgesOnCell"].astype(np.int64) - 1, 0)
    sign_c = np.where(cmask, np.where(cells_on_edge[eoc, 0] == np.arange(nc)[:, None], 1.0, -1.0), 0.0)
    voc = np.where(cmask, g["verticesOnCell"].astype(np.int64) - 1, 0)
    cov = g["cellsOnVertex"].astype(np.int64) - 1
    kite_c = np.where(cmask, (g["kiteAreasOnVertex"][voc] * (cov[voc] == np.arange(nc)[:, None, None])).sum(2) * radius * radius, 0.0)
    eov = g["edgesOnVertex"].astype(np.int64) - 1
    sign_v = np.where(verts_on_edge[eov, 1] == np.arange(nv)[:, None], 1.0, -1.0)
    me2 = g["edgesOnEdge"].shape[1]
    n_eoe = g["nEdgesOnEdge"].astype(np.int64)
    emask = np.arange(me2)[None, :] < n_eoe[:, None]
    eoe = np.where(emask, g["edgesOnEdge"].astype(np.int64) - 1, 0)
    w = np.where(emask, g["weightsOnEdge"], 0.0)
    r = radius
    t = {
        "n_cells": nc, "n_edges": ne, "n_vertices": nv, "radius": r,
        "cells_on_edge": cells_on_edge, "verts_on_edge": verts_on_edge,
        "edges_on_cell": eoc, "cell_mask": cmask.astype(np.float64), "sign_c": sign_c,
        "vertices_on_cell": voc, "kite_c": kite_c, "edges_on_vertex": eov, "sign_v": sign_v, "cells_on_vertex": g["cellsOnVertex"].astype(np.int64) - 1,
        "edges_on_edge": eoe, "weights": w,
        "dc": g["dcEdge"] * r, "dv": g["dvEdge"] * r, "area_c": g["areaCell"] * r * r,
        "area_v": g["areaTriangle"] * r * r, "kite": g["kiteAreasOnVertex"] * r * r,
        "angle_e": g["angleEdge"],
        "xyz_c": np.stack([g["xCell"], g["yCell"], g["zCell"]], 1),
        "xyz_e": np.stack([g["xEdge"], g["yEdge"], g["zEdge"]], 1),
        "xyz_v": np.stack([g["xVertex"], g["yVertex"], g["zVertex"]], 1),
    }
    return {k: (xp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in t.items()}


def div(m, flux):
    """Cell divergence of an edge-normal flux."""
    return (m["sign_c"] * m["dv"][m["edges_on_cell"]] * flux[m["edges_on_cell"]]).sum(1) / m["area_c"]


def grad(m, s):
    """Edge-normal gradient of a cell field."""
    c = m["cells_on_edge"]
    return (s[c[:, 1]] - s[c[:, 0]]) / m["dc"]


def curl(m, u):
    """Vertex relative vorticity of an edge-normal velocity."""
    return (m["sign_v"] * m["dc"][m["edges_on_vertex"]] * u[m["edges_on_vertex"]]).sum(1) / m["area_v"]


def kinetic(m, u):
    """Cell kinetic energy per mass, (1/4A) sum dc dv u^2."""
    e = m["edges_on_cell"]
    return 0.25 * (m["cell_mask"] * m["dc"][e] * m["dv"][e] * u[e] ** 2).sum(1) / m["area_c"]


def tangential(m, f):
    """Perpendicular component sum_e' w f_e' of an edge-normal field."""
    return (m["weights"] * f[m["edges_on_edge"]]).sum(1)


def cell_to_edge(m, s):
    """Mean of a cell field on each edge's two cells."""
    c = m["cells_on_edge"]
    return 0.5 * (s[c[:, 0]] + s[c[:, 1]])


def cell_to_vertex(m, s):
    """Kite-weighted cell field at vertices."""
    return (m["kite"] * s[m["cells_on_vertex"]]).sum(1) / m["area_v"]


def vertex_to_cell(m, s):
    """Kite-weighted cell average of a vertex field."""
    return (m["kite_c"] * s[m["vertices_on_cell"]]).sum(1) / m["area_c"]


def vertex_to_edge(m, s):
    """Mean of a vertex field on each edge's two vertices."""
    v = m["verts_on_edge"]
    return 0.5 * (s[v[:, 0]] + s[v[:, 1]])


def tendency(m, h, u, b, f_v, g=GRAVITY, linear_depth=None):
    """(dh/dt, du/dt); nonlinear energy-conserving TRiSK, or linear f-plane-style if `linear_depth` is set.

    Args: h cells, u edges, b bottom cells, f_v Coriolis at vertices. Returns: tuple.
    """
    if linear_depth is not None:
        f_e = vertex_to_edge(m, f_v)
        return -linear_depth * div(m, u), f_e * tangential(m, u) - g * grad(m, h + b)
    he = cell_to_edge(m, h)
    flux = he * u
    q_v = (curl(m, u) + f_v) / cell_to_vertex(m, h)
    q_e = vertex_to_edge(m, q_v)
    qflux = (m["weights"] * flux[m["edges_on_edge"]] * 0.5 * (q_e[:, None] + q_e[m["edges_on_edge"]])).sum(1)
    return -div(m, flux), qflux - grad(m, g * (h + b) + kinetic(m, u))


def rk4(m, h, u, dt, rhs):
    """One RK4 step; `rhs(h, u) -> (dh, du)`."""
    k1 = rhs(h, u)
    k2 = rhs(h + 0.5 * dt * k1[0], u + 0.5 * dt * k1[1])
    k3 = rhs(h + 0.5 * dt * k2[0], u + 0.5 * dt * k2[1])
    k4 = rhs(h + dt * k3[0], u + dt * k3[1])
    return (h + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            u + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))


def run(m, h, u, b, f_v, dt, steps, g=GRAVITY, linear_depth=None):
    """`steps` RK4 steps; returns (h, u)."""
    def rhs(hh, uu):
        return tendency(m, hh, uu, b, f_v, g, linear_depth)

    for _ in range(steps):
        h, u = rk4(m, h, u, dt, rhs)
    return h, u


def mass(m, h):
    """Total mass sum A h."""
    return float((m["area_c"] * h).sum())


def energy(m, h, u, b, g=GRAVITY):
    """Total energy sum A [h K + g (h^2/2 + h b)]."""
    return float((m["area_c"] * (h * kinetic(m, u) + g * (0.5 * h * h + h * b))).sum())


def edge_normal(m):
    """Unit edge normals (3-vectors) from angleEdge and edge position."""
    x, y, z = (m["xyz_e"][:, i] for i in range(3))
    xp = get_xp()
    lam, phi = xp.arctan2(y, x), xp.arcsin(xp.clip(z, -1, 1))
    east = xp.stack([-xp.sin(lam), xp.cos(lam), xp.zeros_like(lam)], 1)
    north = xp.stack([-xp.sin(phi) * xp.cos(lam), -xp.sin(phi) * xp.sin(lam), xp.cos(phi)], 1)
    a = m["angle_e"][:, None]
    return xp.cos(a) * east + xp.sin(a) * north


def tc2(m, alpha=0.0, u0=None, h0=None, g=GRAVITY):
    """Williamson TC2 state and Coriolis; flow and planetary axis tilted by `alpha` from z.

    Returns: (h cells, u edges, f at vertices, exact h function of xyz).
    """
    r = m["radius"]
    u0 = 2 * np.pi * r / (12 * 86400.0) if u0 is None else u0
    h0 = 2.94e4 / g if h0 is None else h0
    axis = (-np.sin(alpha), 0.0, np.cos(alpha))

    def height(p):
        s = p[:, 0] * axis[0] + p[:, 1] * axis[1] + p[:, 2] * axis[2]
        return h0 - (r * OMEGA * u0 + 0.5 * u0 * u0) / g * s * s

    def fcor(p):
        return 2 * OMEGA * (p[:, 0] * axis[0] + p[:, 1] * axis[1] + p[:, 2] * axis[2])

    n, e = edge_normal(m), m["xyz_e"]
    a = axis
    vel = u0 * get_xp().stack([a[1] * e[:, 2] - a[2] * e[:, 1], a[2] * e[:, 0] - a[0] * e[:, 2], a[0] * e[:, 1] - a[1] * e[:, 0]], 1)
    return height(m["xyz_c"]), (vel * n).sum(1), fcor(m["xyz_v"]), height


def l2_error(m, h, h_ref):
    """Area-weighted relative l2 and linf height error."""
    d = h - h_ref
    a = m["area_c"]
    l2 = float(((a * d * d).sum() / (a * h_ref * h_ref).sum()) ** 0.5)
    return l2, float(abs(d).max() / abs(h_ref).max())
