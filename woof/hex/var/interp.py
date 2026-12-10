"""Barycentric horizontal interpolation from hex/MPAS cell centres to observation locations.

A port of ``oops::UnstructuredInterpolator`` (OOPS 1.13.0, Apache-2.0,
``oops/generic/UnstructuredInterpolator.cc``) with the mesh MPAS-JEDI 4.0.1 hands it
(``Geometry.cc`` lines 36-98, ``mpas_geom_mod.F90`` ``get_coords_and_connectivities``):

* the nodes are the cell centres, at ``lonCell``/``latCell`` converted to degrees with
  ``MPAS_JEDI_RAD2DEG_kr``; the elements are the Delaunay triangles of the dual mesh, one per
  vertex, with corners ``cellsOnVertex(1:3, iVertex)`` in that order.  A regional mesh drops the
  triangles of the outermost vertices (``bdyMaskVertex == 7``);
* node coordinates are ``atlas::mesh::actions::BuildXYZField`` on atlas' Earth sphere
  (radius 6371229 m, ``eckit::geometry::Sphere::convertSphericalToCartesian``), triangle centres
  ``BuildCellCentres`` (the mean of the corners);
* a target point is tested against the 8 triangles whose centres are nearest
  (``oops::GeometryData::containingTriangleAndBarycentricCoords``; equal distances in cell order),
  in order, with ``atlas::interpolation::element::Triag3D::intersects`` (a ray from the point
  through the centre of the sphere, edge tolerance ``1e-15 sqrt(area)``); the first hit gives the
  barycentric weights ``(1 - u - v, u, v)``, which are sorted largest first;
* ``apply`` is ``doApply``'s "default" interpolation (``0 + w0 f0 + w1 f1 + w2 f2``), and
  ``apply_ad`` its adjoint ``doApplyAD``, a scatter in location order.  A location with no
  containing triangle gets the JEDI missing value (and no adjoint).

Correct mode (the default) also refuses, on a regional mesh, a location whose stencil touches a
cell with ``bdyMaskCell != 0`` (the rule of ``docs/grad.md``: those cells are specified, not
analysed), and a triangle hit on the far side of the centre of the sphere (atlas does not test
the ray parameter, so a regional mesh could give an observation its antipode's stencil); exact
mode keeps MPAS-JEDI's stencils.  A missing or non-finite coordinate gets no stencil in either.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import HexVarGeometry

#: atlas::util::Earth::radius()
EARTH_RADIUS = 6371229.0
#: mpas_constants_mod MPAS_JEDI_RAD2DEG_kr
RAD2DEG = 180.0 / 3.1415926535897932384626
DEG2RAD = np.pi / 180.0
#: oops::util::missingValue<double>(): binary32 lowest() * 0.98, widened
MISSING = -3.3347670579048116e38
#: oops::util::missingValue<float>(): binary32 lowest() * 0.99
MISSING_F32 = np.float32(-3.3687953e38)
N_NEAREST = 8
MODES = ("correct", "exact")


def lonlat_to_xyz(lon_deg, lat_deg, radius: float = EARTH_RADIUS) -> np.ndarray:
    """``eckit::geometry::Sphere::convertSphericalToCartesian`` (height 0, longitude put in [-180, 180))."""

    lon = np.asarray(lon_deg, dtype=np.float64)
    lat = np.asarray(lat_deg, dtype=np.float64)
    lam_deg = lon - 360.0 * np.floor((lon + 180.0) / 360.0)
    lam_deg = np.where(lam_deg >= 180.0, lam_deg - 360.0, lam_deg)
    lam = DEG2RAD * lam_deg
    phi = DEG2RAD * lat
    sin_phi = np.sin(phi)
    cos_phi = np.sqrt(1.0 - sin_phi * sin_phi)
    sin_lam = np.where(np.abs(lam_deg) < 180.0, np.sin(lam), 0.0)
    cos_lam = np.where(np.abs(lam_deg) > 90.0, np.cos(lam), np.sqrt(1.0 - sin_lam * sin_lam))
    return np.stack([radius * cos_phi * cos_lam, radius * cos_phi * sin_lam, radius * sin_phi], axis=-1)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _intersect(point: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray):
    """``Triag3D::intersects(Ray(point), 1e-15 sqrt(area))``: (hit, u, v, t), vectorised (atlas
    computes the ray parameter ``t`` but does not test it)."""

    edge1 = v1 - v0
    edge2 = v2 - v0
    area = 0.5 * np.sqrt(_dot(_cross(edge1, edge2), _cross(edge1, edge2)))
    sqrt_area = np.sqrt(area)
    eps_edge = 1e-15 * sqrt_area
    direction = -point
    pvec = _cross(direction, edge2)
    det = _dot(edge1, pvec)
    ok = (np.abs(det) >= 5 * np.finfo(np.float64).eps) & (sqrt_area >= 1e-14 * EARTH_RADIUS)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / det
        tvec = point - v0
        qvec = _cross(tvec, edge1)
        u = _dot(tvec, pvec) * inv
        v = _dot(direction, qvec) * inv
        t = _dot(edge2, qvec) * inv
    w = 1 - (u + v)
    ok &= ~(w < -eps_edge)
    snap = w < 0
    u = np.where(snap, u + 0.5 * w, u)
    v = np.where(snap, v + 0.5 * w, v)
    neg_u = u < 0
    ok &= ~(neg_u & ((u < -eps_edge) | (v < -eps_edge) | (v > 1 + eps_edge)))
    u = np.where(neg_u, 0.0, u)
    v = np.where(neg_u, np.clip(v, 0.0, 1.0), v)
    neg_v = v < 0
    ok &= ~(neg_v & ((v < -eps_edge) | (u < -eps_edge) | (u > 1 + eps_edge)))
    v = np.where(neg_v, 0.0, v)
    u = np.where(neg_v, np.clip(u, 0.0, 1.0), u)
    return ok, u, v, t


@dataclass
class BarycentricInterpolator:
    """Stencils (``index``, ``weight``: (nlocs, 3)) and ``valid`` (nlocs,) for target points."""

    index: np.ndarray
    weight: np.ndarray
    valid: np.ndarray
    n_cells: int

    @classmethod
    def build(cls, geom: HexVarGeometry, lat_deg, lon_deg, *, mode: str = "correct") -> "BarycentricInterpolator":
        from scipy.spatial import cKDTree

        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        nodes = lonlat_to_xyz(geom["lonCell"] * RAD2DEG, geom["latCell"] * RAD2DEG)
        tri = np.asarray(geom["cellsOnVertex"], dtype=np.int64)[:, :3]
        keep = np.all(tri >= 0, axis=1)
        if geom.is_regional and geom.bdy_mask_vertex is not None:
            keep &= geom.bdy_mask_vertex != 7
        tri = tri[keep]
        corners = nodes[tri]                                   # (ntri, 3, 3)
        centres = np.zeros((tri.shape[0], 3))
        for n in range(3):
            centres += corners[:, n, :]
        centres *= 1.0 / 3.0

        lat = np.asarray(lat_deg, dtype=np.float64).ravel()
        lon = np.asarray(lon_deg, dtype=np.float64).ravel()
        usable = (np.isfinite(lat) & np.isfinite(lon) & (lat != MISSING) & (lon != MISSING)
                  & (np.abs(lat) <= 90.0))                     # a missing coordinate gets no stencil
        lat = np.where(usable, lat, 0.0)
        lon = np.where(usable, lon, 0.0)
        lon = np.where(lon < 0.0, lon + 360.0, np.where(lon >= 360.0, lon - 360.0, lon))  # PointLonLat::normalise
        points = lonlat_to_xyz(lon, lat)
        nloc = points.shape[0]
        k = min(N_NEAREST, tri.shape[0])
        dist, cand = cKDTree(centres).query(points, k=k)
        dist, cand = dist.reshape(nloc, k), cand.reshape(nloc, k)
        order = np.lexsort((cand, dist), axis=-1) if nloc else np.zeros((0, k), dtype=np.int64)
        cand = np.take_along_axis(cand, order, axis=1)          # by distance, ties by cell index

        index = np.zeros((nloc, 3), dtype=np.int64)
        weight = np.zeros((nloc, 3))
        valid = np.zeros(nloc, dtype=bool)
        found = np.zeros(nloc, dtype=bool)
        for j in range(k):
            c = cand[:, j]
            v0, v1, v2 = corners[c, 0], corners[c, 1], corners[c, 2]
            hit, u, v, t = _intersect(points, v0, v1, v2)
            hit &= usable
            if mode == "correct":                              # the near side only: the antipode's triangle is t > 1
                hit &= (t >= 0.0) & (t <= 1.0)
            new = hit & ~found
            if np.any(new):
                b0 = 1.0 - u[new] - v[new]
                b0 = np.where(b0 < 0.0, 0.0, b0)
                bary = np.stack([b0, u[new], v[new]], axis=1)
                idx = tri[c[new]]
                perm = np.argsort(-bary, axis=1, kind="stable")  # std::sort on 3 items: insertion, stable
                weight[new] = np.take_along_axis(bary, perm, axis=1)
                index[new] = np.take_along_axis(idx, perm, axis=1)
                found |= new
        valid = found
        if mode == "correct" and geom.is_regional and geom.bdy_mask_cell is not None:
            valid &= ~np.any(geom.bdy_mask_cell[index] != 0, axis=1)
        return cls(index=index, weight=weight, valid=valid, n_cells=geom.n_cells)

    @property
    def n_locs(self) -> int:
        return int(self.valid.shape[0])

    def apply(self, field: np.ndarray) -> np.ndarray:
        """(nCells[, nlev]) -> (nlocs[, nlev]); invalid locations get :data:`MISSING`."""

        f = np.asarray(field, dtype=np.float64)
        surface = f.ndim == 1
        f2 = f[:, None] if surface else f
        out = np.zeros((self.n_locs, f2.shape[1]))
        for j in range(3):
            out = out + self.weight[:, j:j + 1] * f2[self.index[:, j]]
        out[~self.valid] = MISSING
        return out[:, 0] if surface else out

    def apply_ad(self, values: np.ndarray) -> np.ndarray:
        """Adjoint of :meth:`apply` into a zeroed (nCells[, nlev]) field, location by location."""

        y = np.asarray(values, dtype=np.float64)
        surface = y.ndim == 1
        y2 = np.where(self.valid[:, None], y[:, None] if surface else y, 0.0)
        out = np.zeros((self.n_cells, y2.shape[1]))
        prod = (self.weight[:, :, None] * y2[:, None, :]).reshape(-1, y2.shape[1])  # (loc, j) in order
        np.add.at(out, self.index.ravel(), prod)
        return out[:, 0] if surface else out
