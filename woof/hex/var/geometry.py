"""The mesh tables variational DA on a hex mesh reads, in binary64.

``HexVarGeometry`` holds what MPAS-JEDI 4.0.1's geometry holds (``mpas_geom_mod.F90`` ``geo_setup``
copies them out of the MPAS mesh pool): connectivity (zero-based here), lengths, cell, triangle
and kite areas, latitude and longitude, the vertical grid ``zgrid`` and the boundary masks.  The
mesh file stores these in binary32 (MPAS's default output precision); a binary64 MPAS reads them
and promotes each word exactly, and so does this module.

MPAS does not use the stored ``edgeNormalVectors``, ``cellTangentPlane`` and
``coeffs_reconstruct``: ``atm_mpas_init_block`` (``mpas_atm_core.F:543``) recomputes them from the
coordinates (``mpas_rbf_interp_initialize`` -> ``mpas_initialize_vectors``,
``mpas_vector_operations.F:652``; ``mpas_init_reconstruct``, ``mpas_vector_reconstruction.F:61``),
and MPAS-JEDI's reconstruction and ``uv_cell_to_edges`` use the recomputed binary64 values.  They
are recomputed here the same way, operation for operation (the RBF solve is MPAS's own
partial-pivoting Gaussian elimination, ``mpas_rbf_interpolation.F`` ``mpas_legs``/``elgs``), so
an increment computed here matches MPAS-JEDI's to the last few words.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

#: Mesh variables read from an MPAS grid/static/invariant file.
MESH_FIELDS = (
    "latCell", "lonCell", "xCell", "yCell", "zCell", "xEdge", "yEdge", "zEdge",
    "nEdgesOnCell", "edgesOnCell", "cellsOnCell", "cellsOnEdge", "verticesOnEdge", "cellsOnVertex",
    "edgesOnVertex", "kiteAreasOnVertex", "areaTriangle", "areaCell", "dcEdge", "dvEdge",
)
#: Connectivity variables (one-based in MPAS files, zero-based here; -1 marks a missing entry).
CONNECTIVITY = ("edgesOnCell", "cellsOnCell", "cellsOnEdge", "verticesOnEdge", "cellsOnVertex",
                "edgesOnVertex")


class GeometryRefusal(ValueError):
    """A mesh this module cannot use; the message names why."""


def _unit(vectors: np.ndarray) -> np.ndarray:
    """``mpas_unit_vec_in_r3``: v / sqrt(v1**2 + v2**2 + v3**2), row by row."""

    magnitude = np.sqrt(vectors[:, 0] ** 2 + vectors[:, 1] ** 2 + vectors[:, 2] ** 2)
    return vectors / magnitude[:, None]


def _fix_periodicity(pxi: np.ndarray, xci: np.ndarray, period: float) -> np.ndarray:
    """``mpas_fix_periodicity`` (``mpas_vector_operations.F:861``)."""

    dist = pxi - xci
    return np.where(np.abs(dist) > period * 0.5, pxi - np.sign(dist) * period, pxi)


def initialize_vectors(arrays: Mapping[str, np.ndarray], *, on_a_sphere: bool = True, is_periodic: bool = False,
                       x_period: float = 0.0, y_period: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``mpas_initialize_vectors``: binary64 edge normals and cell tangent planes.

    Returns ``edgeNormalVectors`` (nEdges, 3) and ``cellTangentPlane`` (nCells, 2, 3).  ``arrays``
    holds float64 coordinates and zero-based connectivity (missing cells are -1)."""

    x, y, z = arrays["xCell"], arrays["yCell"], arrays["zCell"]
    xe, ye, ze = arrays["xEdge"], arrays["yEdge"], arrays["zEdge"]
    n_cells = x.shape[0]
    if on_a_sphere:
        vertical = _unit(np.stack([x, y, z], axis=1))
    else:
        vertical = np.tile(np.array([0.0, 0.0, 1.0]), (n_cells, 1))
    coe = arrays["cellsOnEdge"]
    c1, c2 = coe[:, 0], coe[:, 1]
    missing1, missing2 = c1 < 0, c2 < 0
    s1, s2 = np.where(missing1, 0, c1), np.where(missing2, 0, c2)

    def comp(cell_a, cell_b, coord_cell, coord_edge, period):
        # interior: cell2 - cell1; cell1 missing: cell2 - edge; cell2 missing: edge - cell1
        b = coord_cell[cell_b]
        a = coord_cell[cell_a]
        if is_periodic and period:
            interior = _fix_periodicity(b, a, period) - a
            first = b - _fix_periodicity(coord_edge, b, period)
            second = _fix_periodicity(coord_edge, a, period) - a
        else:
            interior = b - a
            first = b - coord_edge
            second = coord_edge - a
        return np.where(missing1, first, np.where(missing2, second, interior))

    normals = np.stack([
        comp(s1, s2, x, xe, x_period),
        comp(s1, s2, y, ye, y_period),
        np.where(missing1, z[s2] - ze, np.where(missing2, ze - z[s1], z[s2] - z[s1])),
    ], axis=1)
    normals = _unit(normals)

    first_edge = arrays["edgesOnCell"][:, 0]
    n = normals[first_edge]
    r = vertical
    dot = n[:, 0] * r[:, 0] + n[:, 1] * r[:, 1] + n[:, 2] * r[:, 2]
    x_hat = _unit(n - dot[:, None] * r)
    y_hat = np.stack([
        r[:, 1] * x_hat[:, 2] - r[:, 2] * x_hat[:, 1],
        r[:, 2] * x_hat[:, 0] - r[:, 0] * x_hat[:, 2],
        r[:, 0] * x_hat[:, 1] - r[:, 1] * x_hat[:, 0],
    ], axis=1)
    y_hat = _unit(y_hat)
    return normals, np.stack([x_hat, y_hat], axis=1)


def _elgs_legs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``mpas_legs`` (``elgs`` + substitution) on a batch: a (batch, n, n), b (batch, n).

    Scaled partial pivoting exactly as MPAS writes it: the same pivot choice (first strict
    maximum), the same elimination order, the same back substitution, word for word."""

    a = a.copy()
    b = b.copy()
    batch, n, _ = a.shape
    rows = np.arange(batch)
    indx = np.tile(np.arange(n), (batch, 1))
    c = np.max(np.abs(a), axis=2)
    for j in range(n - 1):
        pi1 = np.zeros(batch)
        k = np.zeros(batch, dtype=np.int64)
        for i in range(j, n):
            pi = np.abs(a[rows, indx[:, i], j]) / c[rows, indx[:, i]]
            better = pi > pi1
            pi1 = np.where(better, pi, pi1)
            k = np.where(better, i, k)
        itmp = indx[:, j].copy()
        indx[:, j] = indx[rows, k]
        indx[rows, k] = itmp
        for i in range(j + 1, n):
            ri, rj = indx[:, i], indx[:, j]
            pj = a[rows, ri, j] / a[rows, rj, j]
            a[rows, ri, j] = pj
            for kk in range(j + 1, n):
                a[rows, ri, kk] = a[rows, ri, kk] - pj * a[rows, rj, kk]
    for i in range(n - 1):
        for j in range(i + 1, n):
            ri, rI = indx[:, j], indx[:, i]
            b[rows, ri] = b[rows, ri] - a[rows, ri, i] * b[rows, rI]
    x = np.zeros((batch, n))
    x[:, n - 1] = b[rows, indx[:, n - 1]] / a[rows, indx[:, n - 1], n - 1]
    for i in range(n - 2, -1, -1):
        ri = indx[:, i]
        xi = b[rows, ri]
        for j in range(i + 1, n):
            xi = xi - a[rows, ri, j] * x[:, j]
        x[:, i] = xi / a[rows, ri, i]
    return x


def init_reconstruct(arrays: Mapping[str, np.ndarray], normals: np.ndarray, tangent_plane: np.ndarray, *,
                     is_periodic: bool = False, x_period: float = 0.0, y_period: float = 0.0) -> np.ndarray:
    """``mpas_init_reconstruct``: binary64 ``coeffs_reconstruct`` (nCells, maxEdges, 3).

    For each cell, ``mpas_rbf_interp_func_3D_plane_vec_const_dir_comp_coeffs`` with the inverse
    multiquadric RBF 1/sqrt(1 + r^2/alpha^2), alpha the mean centre-to-edge distance; cells are
    batched by edge count (the matrix order is nEdgesOnCell + 2)."""

    counts = np.asarray(arrays["nEdgesOnCell"], dtype=np.int64)
    eoc = arrays["edgesOnCell"]
    n_cells, max_edges = eoc.shape
    centres = np.stack([arrays["xCell"], arrays["yCell"], arrays["zCell"]], axis=1)
    edges_xyz = np.stack([arrays["xEdge"], arrays["yEdge"], arrays["zEdge"]], axis=1)
    out = np.zeros((n_cells, max_edges, 3))
    for count in np.unique(counts):
        cells = np.nonzero(counts == count)[0]
        p = int(count)
        e = eoc[cells, :p]
        loc = edges_xyz[e]                       # (b, p, 3)
        cc = centres[cells]                      # (b, 3)
        if is_periodic:
            loc = loc.copy()
            if x_period:
                loc[..., 0] = _fix_periodicity(loc[..., 0], cc[:, None, 0], x_period)
            if y_period:
                loc[..., 1] = _fix_periodicity(loc[..., 1], cc[:, None, 1], y_period)
        nrm = normals[e]                         # (b, p, 3)
        alpha = np.zeros(cells.size)
        for i in range(p):
            d = cc - loc[:, i, :]
            alpha = alpha + np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
        alpha = alpha / p
        basis = tangent_plane[cells]             # (b, 2, 3)

        def sum3(u, v):
            return u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1] + u[..., 2] * v[..., 2]

        planar_src = np.stack([sum3(loc, basis[:, None, 0, :]), sum3(loc, basis[:, None, 1, :])], axis=-1)
        planar_unit = np.stack([sum3(nrm, basis[:, None, 0, :]), sum3(nrm, basis[:, None, 1, :])], axis=-1)
        planar_dst = np.stack([sum3(cc, basis[:, 0, :]), sum3(cc, basis[:, 1, :])], axis=-1)
        size = p + 2
        matrix = np.zeros((cells.size, size, size))
        rhs = np.zeros((cells.size, size, 2))
        a2 = alpha ** 2
        for j in range(p):
            for i in range(j, p):
                dd = planar_src[:, i, :] - planar_src[:, j, :]
                r2 = (dd[:, 0] ** 2 + dd[:, 1] ** 2) / a2
                rbf = 1 / np.sqrt(1 + r2)
                dot = planar_unit[:, i, 0] * planar_unit[:, j, 0] + planar_unit[:, i, 1] * planar_unit[:, j, 1]
                matrix[:, i, j] = rbf * dot
                matrix[:, j, i] = matrix[:, i, j]
        for j in range(p):
            dd = planar_dst - planar_src[:, j, :]
            r2 = (dd[:, 0] ** 2 + dd[:, 1] ** 2) / a2
            rbf = 1 / np.sqrt(1 + r2)
            rhs[:, j, :] = rbf[:, None] * planar_unit[:, j, :]
        for i in range(p):
            matrix[:, i, p:p + 2] = planar_unit[:, i, :]
            matrix[:, p:p + 2, i] = matrix[:, i, p:p + 2]
        rhs[:, p, 0] = 1.0
        rhs[:, p + 1, 1] = 1.0
        coeff1 = _elgs_legs(matrix, rhs[:, :, 0])
        coeff2 = _elgs_legs(matrix, rhs[:, :, 1])
        for k in range(3):
            out[cells, :p, k] = basis[:, None, 0, k] * coeff1[:, :p] + basis[:, None, 1, k] * coeff2[:, :p]
    return out


@dataclass
class HexVarGeometry:
    """The binary64 mesh tables of one hex/MPAS mesh, single-domain (no halo).

    Arrays are zero-based; -1 marks a missing neighbour.  ``zgrid`` is (nCells, nVertLevels+1)
    heights of the w levels (metres) when known."""

    arrays: dict[str, np.ndarray]
    on_a_sphere: bool = True
    is_regional: bool = False
    zgrid: np.ndarray | None = None
    bdy_mask_cell: np.ndarray | None = None
    bdy_mask_edge: np.ndarray | None = None
    bdy_mask_vertex: np.ndarray | None = None
    source: str = ""
    derived: dict[str, np.ndarray] = field(default_factory=dict)

    # --- sizes -------------------------------------------------------------------------------
    @property
    def n_cells(self) -> int:
        return int(self.arrays["latCell"].shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.arrays["cellsOnEdge"].shape[0])

    @property
    def n_vertices(self) -> int:
        return int(self.arrays["cellsOnVertex"].shape[0])

    @property
    def n_levels(self) -> int:
        if self.zgrid is None:
            raise GeometryRefusal("this geometry carries no vertical grid (zgrid)")
        return int(self.zgrid.shape[1] - 1)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    # --- run-time tables MPAS recomputes ------------------------------------------------------
    def _vectors(self) -> None:
        if "edgeNormalVectors" not in self.derived:
            normals, plane = initialize_vectors(self.arrays, on_a_sphere=self.on_a_sphere)
            self.derived["edgeNormalVectors"] = normals
            self.derived["cellTangentPlane"] = plane

    @property
    def edge_normal_vectors(self) -> np.ndarray:
        self._vectors()
        return self.derived["edgeNormalVectors"]

    @property
    def cell_tangent_plane(self) -> np.ndarray:
        self._vectors()
        return self.derived["cellTangentPlane"]

    @property
    def coeffs_reconstruct(self) -> np.ndarray:
        if "coeffs_reconstruct" not in self.derived:
            self.derived["coeffs_reconstruct"] = init_reconstruct(
                self.arrays, self.edge_normal_vectors, self.cell_tangent_plane)
        return self.derived["coeffs_reconstruct"]

    # --- vertical ----------------------------------------------------------------------------
    @property
    def zmid(self) -> np.ndarray:
        """Heights of the theta (half) levels, 0.5*(zgrid(k) + zgrid(k+1)), (nCells, nVertLevels)."""

        if self.zgrid is None:
            raise GeometryRefusal("this geometry carries no vertical grid (zgrid)")
        return 0.5 * (self.zgrid[:, :-1] + self.zgrid[:, 1:])

    # --- construction ------------------------------------------------------------------------
    @classmethod
    def from_arrays(cls, arrays: Mapping[str, Any], *, one_based: bool, zgrid: Any = None,
                    on_a_sphere: bool = True, is_regional: bool = False,
                    bdy_mask: Mapping[str, Any] | None = None, source: str = "") -> "HexVarGeometry":
        missing = [name for name in MESH_FIELDS if name not in arrays]
        if missing:
            raise GeometryRefusal(f"the mesh lacks {missing}")
        out: dict[str, np.ndarray] = {}
        for name in MESH_FIELDS:
            value = np.asarray(arrays[name])
            if name in CONNECTIVITY:
                value = value.astype(np.int64)
                if one_based:
                    value = value - 1          # MPAS: 0 marks missing -> -1
                value = np.where(value < 0, -1, value)
            elif name == "nEdgesOnCell":
                value = value.astype(np.int64)
            else:
                value = value.astype(np.float64)
            out[name] = value
        masks = dict(bdy_mask or {})
        z = None if zgrid is None else np.asarray(zgrid, dtype=np.float64)
        if z is not None and z.shape[0] != out["latCell"].shape[0]:
            raise GeometryRefusal(f"zgrid has {z.shape[0]} columns for {out['latCell'].shape[0]} cells")
        return cls(arrays=out, on_a_sphere=on_a_sphere, is_regional=is_regional, zgrid=z,
                   bdy_mask_cell=_mask(masks.get("bdyMaskCell")), bdy_mask_edge=_mask(masks.get("bdyMaskEdge")),
                   bdy_mask_vertex=_mask(masks.get("bdyMaskVertex")), source=source)

    @classmethod
    def from_mesh(cls, mesh: Any, *, zgrid: Any = None) -> "HexVarGeometry":
        """From a ``woof.hex.mesh.Mesh`` (zero-based connectivity already)."""

        arrays = mesh.arrays
        regional = bool(np.any(np.asarray(arrays["bdyMaskCell"]) != 0)) if "bdyMaskCell" in arrays else False
        if zgrid is None and "zgrid" in arrays:
            zgrid = arrays["zgrid"]
        masks = {name: arrays[name] for name in ("bdyMaskCell", "bdyMaskEdge", "bdyMaskVertex") if name in arrays}
        attrs = getattr(mesh, "attrs", None) or {}
        on_sphere = str(attrs.get("on_a_sphere", "YES")).strip().upper() in ("YES", "TRUE", "T", "1")
        return cls.from_arrays(arrays, one_based=False, zgrid=zgrid, on_a_sphere=on_sphere, is_regional=regional,
                               bdy_mask=masks, source="woof.hex.mesh.Mesh")

    @classmethod
    def from_mpas_file(cls, path: str | Path, *, vertical: str | Path | None = None,
                       is_regional: bool | None = None) -> "HexVarGeometry":
        """From an MPAS grid, static, init or invariant file (one-based connectivity).

        ``zgrid`` is read from ``vertical`` when given, else from ``path`` if it has one.
        ``is_regional`` defaults to "any bdyMaskCell != 0" (MPAS-JEDI uses ``config_apply_lbcs``)."""

        from netCDF4 import Dataset

        with Dataset(path) as ds:
            ds.set_auto_mask(False)
            arrays = {name: np.asarray(ds[name][:]) for name in MESH_FIELDS if name in ds.variables}
            masks = {name: np.asarray(ds[name][:]) for name in ("bdyMaskCell", "bdyMaskEdge", "bdyMaskVertex")
                     if name in ds.variables}
            on_sphere = str(getattr(ds, "on_a_sphere", "YES")).strip().upper() in ("YES", "TRUE", "T", "1")
            zgrid = np.asarray(ds["zgrid"][:]) if "zgrid" in ds.variables else None
        if vertical is not None:
            with Dataset(vertical) as ds:
                ds.set_auto_mask(False)
                zgrid = np.asarray(ds["zgrid"][:])
        if is_regional is None:
            is_regional = bool("bdyMaskCell" in masks and np.any(masks["bdyMaskCell"] != 0))
        return cls.from_arrays(arrays, one_based=True, zgrid=zgrid, on_a_sphere=on_sphere,
                               is_regional=is_regional, bdy_mask=masks, source=str(Path(path).name))


def _mask(value: Any) -> np.ndarray | None:
    return None if value is None else np.asarray(value, dtype=np.int64)
