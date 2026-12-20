"""MPAS-Ocean v8.4.2: a global-ocean initial state on an arbitrary (culled) spherical MPAS mesh.

v8.4.2's own ``global_ocean`` init configuration (``mpas_ocn_init_global_ocean.F``) is not ported
(:mod:`woof.hex.mpas_ocean.init_v842` refuses it by name): it reads its topography and tracers from
files on a lat-lon grid and interpolates them bilinearly to the cell centres. This module builds the
same initial state, in the same order and with v8.4.2's own routines where they exist, from a
bathymetry and an ocean analysis on regular lat-lon grids, for X1/H1 (the hex atmosphere and MPAS-O
on one mesh culled to ocean):

1. **Reference levels** (``ocn_init_setup_global_ocean_read_depth_levels``): a v8.4.2 vertical grid
   (:func:`woof.hex.mpas_ocean.init_v842.vertical_grid`, default ``60layerPHC``: 60 layers, 5 m at the
   top, 5375 m deep), ``refBottomDepth = depth * interface(k+1)`` as the idealised cases set it.
2. **Bathymetry** (``ocn_init_setup_global_ocean_create_model_topo``): ``bottomDepthObserved`` is the
   cell mean of the source depth over the cell's polygon (not v8.4.2's bilinear sample at the cell
   centre; see *Horizontal remapping*), over the cell's wet part (elevation below 0), and
   ``oceanFracObserved`` its wet area fraction, as compass's renormalised conservative topography
   remap gives them. Then v8.4.2's loop word for word: ``minimum_levels`` is the first level whose
   ``refBottomDepth`` is deeper than ``config_global_ocean_minimum_depth`` (15 m, the Registry
   default: level 3, 25 m), ``bottomDepth = max(bottomDepthObserved, refBottomDepth(minimum_levels))``,
   ``maxLevelCell`` the first level reaching it, a column deeper than the grid clamped to the grid's
   bottom; then ``config_global_ocean_smooth_topography`` (on by default: a cell deeper than all its
   neighbours is raised to one level below the deepest, :func:`smooth_topography`).
   ``config_global_ocean_deepen_critical_passages`` (on by default) reads a critical-passages
   transect mask from the mesh file; the meshes here carry none, so it is a no-op, as in v8.4.2
   without that mask. Every cell of the culled mesh is ocean (the mesh was culled with the *atmosphere's*
   landmask, :func:`ocean_cell_mask`), so a cell the bathymetry calls land (no wet point, or a mean
   shallower than the minimum) takes the minimum depth: v8.4.2's clamp. ``oceanFracObserved`` is
   reported, not used as v8.4.2's 0.5 test (that test would contradict the atmosphere's mask).
3. **Partial bottom cells and the layers** (``ocn_init_ssh_and_landIcePressure_vertical_grid``):
   :func:`init_v842.alter_bottom_depth_for_pbcs` (``config_alter_ICs_for_pbcs`` on,
   ``partial_cell``, ``config_min_pbc_fraction`` 0.10 by default), then
   :func:`init_v842.thickness_from_bottom_depth` (``layerThickness``, ``restingThickness``, ``zMid``;
   stretched to the ssh when the ssh is not zero), on the device, word for word with v8.4.2.
4. **Tracers** (``ocn_init_setup_global_ocean_interpolate_tracers``): T and S cell-meaned on the
   analysis' own levels (``interpActiveTracer``), the cells or levels the analysis has no water for
   filled (*Land fill*), then ``ocn_init_interpolation_linear_vert`` with ``extrapolate=.false.``
   (:func:`linear_vert`, word for word) to each column's ``zMid`` for levels ``1..maxLevelCell``;
   the levels below stay 0, as v8.4.2's allocation leaves them. HYCOM's ``water_temp`` is in-situ
   temperature; v8.4.2's EOS takes potential temperature, so it is converted
   (:func:`potential_temperature`, UNESCO 1983, Fofonoff and Millard, referenced to the surface, the
   pressure from the depth by Saunders 1981) unless the analysis says it is potential already.
5. **ssh and velocity**: ``ssh = 0`` and ``normalVelocity = 0`` by default (a resting start with the
   analysis' T/S, as v8.4.2's global_ocean does). ``ssh='analysis'``: the cell-mean ``surf_el`` minus
   its area mean over the mesh, the layers stretched to it (z-star, v8.4.2's routine).
   ``velocity='analysis'``: the analysis' u/v, cell-meaned and vertically interpolated like the
   tracers (missing water is 0, not filled), averaged to each edge from its two cells and projected
   on the edge normal (``u cos(angleEdge) + v sin(angleEdge)``) for the levels both cells have; an
   edge with one cell is 0.
6. **Coriolis**: ``fCell``, ``fEdge`` and ``fVertex`` = 2 omega sin(lat) (``omega = 7.29212e-5``,
   ``mpas_constants``) where the mesh file carries none (an atmosphere mesh does not), as MPAS's mesh
   tools write them.

**Horizontal remapping.** Each source grid point (its lat-lon centre) is assigned to the cell whose
geodesic polygon (its ``verticesOnCell``, great-circle edges) contains it; a point inside no kept
cell (culled land) is dropped. The cell value is the cos(latitude)-weighted mean of its points:
a first-order conservative remap of the source as sampled at its points (the area of a regular
lat-lon point is proportional to cos(latitude)). The bathymetry is first block-averaged
(``bathymetry_block`` source points a side, default 4: ETOPO 2022 60 s to 4 arc-minutes, about 7 km,
some 250 blocks per 120 km cell) to keep the point count manageable; a block straddling two cells
counts for the one its centre lies in. v8.4.2 itself samples bilinearly at the cell centre, which at
120 km aliases the 1 km bathymetry; the mean is the better-defined field for a coarse mesh (and the
one compass's ``remap_topography`` builds).

**Land fill** (compass extrapolates its WOA input into land before v8.4.2's init reads it): on each
analysis level, a cell with no analysis water takes the mean of its filled neighbours
(``cellsOnCell``), pass by pass until nothing changes; a cell still empty takes the value of the
level above; a column still empty (a basin the analysis does not reach, e.g. south of HYCOM's 80 S)
takes the nearest filled cell's on that level.

Everything but steps 1 and 3 is host NumPy (a one-off preprocessing, as v8.4.2's init mode is its
own executable); steps 1 and 3 are v8.4.2's kernels on the device (CUDA, Metal or host).

:func:`build_init_file` writes the init file (:mod:`.stream_io_v842`: the mesh stream and the
``input`` stream's fields) that ``woof hex ocean run`` (:mod:`.run_v842`) and the E3SM-coupled
:class:`woof.hex.coupled.hybrid_ocean.HybridOcean` start from (cold start, KPP and GM are namelist
choices of the forward run, not of the init).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from woof.hex.errors import ConfigurationRefusal

SOURCE_FILES = (
    "src/core_ocean/mode_init/mpas_ocn_init_global_ocean.F:107-561 (ocn_init_setup_global_ocean)",
    "src/core_ocean/mode_init/mpas_ocn_init_global_ocean.F:838-1049 (create_model_topo)",
    "src/core_ocean/mode_init/mpas_ocn_init_global_ocean.F:1548-1628 (read_depth_levels)",
    "src/core_ocean/mode_init/mpas_ocn_init_global_ocean.F:2198-2380 (interpolate_tracers)",
    "src/core_ocean/mode_init/mpas_ocn_init_interpolation.F:88-156 (linear_vert)",
    "src/core_ocean/mode_init/mpas_ocn_init_ssh_and_landIcePressure.F:91-103 (vertical_grid)",
)
#: mpas_constants' omega (rad/s)
OMEGA = 7.29212e-5
#: MPAS-Atmosphere's sphere radius (init_atmosphere scales a unit-sphere grid by it)
MPAS_A_SPHERE_RADIUS = 6371229.0
#: the fixed grids' depth: their last interface (PHC's table is in cm)
GRID_DEPTH = {"60layerPHC": 5375.0, "42layerWOCE": 5874.999, "100layerACMEv1": 6000.0}
#: Registry_global_ocean.xml: config_global_ocean_minimum_depth
DEFAULT_MINIMUM_DEPTH = 15.0
SSH_CHOICES = ("zero", "analysis")
VELOCITY_CHOICES = ("rest", "analysis")


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


# ---------------------------------------------------------------- the sources


@dataclass
class Bathymetry:
    """Elevation (m, positive up; ocean negative) on a regular lat-lon grid (degrees, ascending)."""

    lat: np.ndarray
    lon: np.ndarray
    elevation: np.ndarray
    source: str = ""


@dataclass
class Analysis:
    """An ocean analysis on a regular lat-lon grid (degrees, ascending) and z levels.

    ``depth`` (m, positive down, ascending, the first may be 0); ``temperature`` and ``salinity``
    ``(nz, ny, nx)``, NaN where there is no water; ``ssh``, ``u``, ``v`` optional (``(ny, nx)``,
    ``(nz, ny, nx)``); ``temperature_kind`` 'in_situ' or 'potential'."""

    lat: np.ndarray
    lon: np.ndarray
    depth: np.ndarray
    temperature: np.ndarray
    salinity: np.ndarray
    ssh: np.ndarray | None = None
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    temperature_kind: str = "in_situ"
    source: str = ""


def load_bathymetry(path) -> Bathymetry:
    """The ``.npz`` ``tools/fetch_mpas_ocean_init_data.py`` writes (``lat``, ``lon``, ``elevation``)."""
    with np.load(Path(path)) as z:
        return Bathymetry(lat=np.asarray(z["lat"], np.float64), lon=np.asarray(z["lon"], np.float64),
                          elevation=np.asarray(z["elevation"], np.float32),
                          source=str(z["source"]) if "source" in z else str(path))


def load_analysis(path) -> Analysis:
    """The ``.npz`` ``tools/fetch_mpas_ocean_init_data.py`` writes."""
    with np.load(Path(path)) as z:
        get = (lambda k: np.asarray(z[k], np.float32) if k in z else None)  # noqa: E731
        return Analysis(lat=np.asarray(z["lat"], np.float64), lon=np.asarray(z["lon"], np.float64),
                        depth=np.asarray(z["depth"], np.float64), temperature=get("temperature"),
                        salinity=get("salinity"), ssh=get("ssh"), u=get("u"), v=get("v"),
                        temperature_kind=str(z["temperature_kind"]) if "temperature_kind" in z else "in_situ",
                        source=str(z["source"]) if "source" in z else str(path))


# ---------------------------------------------------------------- the mesh


@dataclass
class CellGeometry:
    """What the remap needs of an MPAS mesh: cell and vertex positions (radians), 0-based
    connectivity (-1: none), cell areas."""

    lat: np.ndarray
    lon: np.ndarray
    n_edges_on_cell: np.ndarray
    cells_on_cell: np.ndarray
    vertices_on_cell: np.ndarray
    lat_vertex: np.ndarray
    lon_vertex: np.ndarray
    area: np.ndarray
    _tree: object = field(default=None, repr=False)

    @property
    def n_cells(self) -> int:
        return int(self.lat.shape[0])

    @classmethod
    def from_arrays(cls, arrays, *, one_based: bool) -> "CellGeometry":
        """From MPAS arrays (a :class:`woof.hex.mesh.Mesh`'s, or a file's): ``one_based`` for a
        file's 1-based connectivity (0 or n+1: none)."""
        n = int(np.asarray(arrays["nEdgesOnCell"]).shape[0])
        nv = int(np.asarray(arrays["latVertex"]).shape[0])

        def conn(name, size):
            a = np.asarray(arrays[name]).astype(np.int64)
            a = a - 1 if one_based else a.copy()
            a[(a < 0) | (a >= size)] = -1
            return a

        return cls(lat=np.asarray(arrays["latCell"], np.float64), lon=np.asarray(arrays["lonCell"], np.float64),
                   n_edges_on_cell=np.asarray(arrays["nEdgesOnCell"]).astype(np.int64),
                   cells_on_cell=conn("cellsOnCell", n), vertices_on_cell=conn("verticesOnCell", nv),
                   lat_vertex=np.asarray(arrays["latVertex"], np.float64),
                   lon_vertex=np.asarray(arrays["lonVertex"], np.float64),
                   area=np.asarray(arrays["areaCell"], np.float64))

    @classmethod
    def from_pools(cls, mesh: dict) -> "CellGeometry":
        """From :func:`stream_io_v842.read_input`'s host mesh pool (garbage element last, 1-based)."""
        n, nv = int(mesh["nCells"]), int(mesh["nVertices"])
        arrays = {k: np.asarray(mesh[k])[:n] for k in ("latCell", "lonCell", "nEdgesOnCell", "cellsOnCell",
                                                       "verticesOnCell", "areaCell")}
        arrays.update({k: np.asarray(mesh[k])[:nv] for k in ("latVertex", "lonVertex")})
        return cls.from_arrays(arrays, one_based=True)

    def tree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(_xyz(self.lat, self.lon))
        return self._tree


def _xyz(lat, lon) -> np.ndarray:
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    c = np.cos(lat)
    return np.stack([c * np.cos(lon), c * np.sin(lon), np.sin(lat)], axis=-1)


def _inside(geom: CellGeometry, cells: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each point lies in its cell's geodesic polygon (closed: on an edge counts)."""
    ok = cells >= 0
    out = np.zeros(cells.shape[0], bool)
    if not ok.any():
        return out
    c = cells[ok]
    p = points[ok]
    voc = geom.vertices_on_cell[c]
    ne = geom.n_edges_on_cell[c]
    vxyz = _xyz(geom.lat_vertex, geom.lon_vertex)
    centre = _xyz(geom.lat[c], geom.lon[c])
    inside = np.ones(c.shape[0], bool)
    me = voc.shape[1]
    for i in range(me):
        use = i < ne
        a = vxyz[np.where(use, voc[:, i], 0)]
        b = vxyz[np.where(use, voc[np.arange(c.shape[0]), np.where(i + 1 < ne, i + 1, 0)], 0)]
        normal = np.cross(a, b)
        side = np.sign(np.einsum("ij,ij->i", normal, centre))
        # the point on the centre's side of each edge's great circle (a small tolerance: on the edge)
        tol = 1e-12 * np.linalg.norm(normal, axis=1)
        inside &= ~use | (np.einsum("ij,ij->i", normal, p) * side >= -tol)
    out[np.flatnonzero(ok)] = inside
    return out


def sample_cells(geom: CellGeometry, lat_deg, lon_deg, *, chunk: int = 2_000_000, k: int = 4) -> np.ndarray:
    """The cell (0-based) whose geodesic polygon holds each point (degrees), -1 for none.

    The nearest cell centres first (an MPAS cell is its centre's Voronoi region), each tested
    against the polygon; a point in no kept cell's polygon (culled land) is -1."""
    lat = np.deg2rad(np.asarray(lat_deg, np.float64).ravel())
    lon = np.deg2rad(np.asarray(lon_deg, np.float64).ravel())
    out = np.full(lat.shape[0], -1, np.int64)
    tree = geom.tree()
    kk = min(k, geom.n_cells)
    for start in range(0, lat.shape[0], chunk):
        s = slice(start, min(start + chunk, lat.shape[0]))
        p = _xyz(lat[s], lon[s])
        _, idx = tree.query(p, k=kk)
        idx = idx.reshape(p.shape[0], kk)
        got = np.full(p.shape[0], -1, np.int64)
        todo = np.ones(p.shape[0], bool)
        for j in range(kk):
            if not todo.any():
                break
            cand = np.where(todo, idx[:, j], -1)
            hit = _inside(geom, cand, p) & todo
            got[hit] = cand[hit]
            todo &= ~hit
        out[s] = got
    return out


@dataclass
class _Sampling:
    """A regular grid's points assigned to cells (``point`` -> ``cell``), with cos(latitude) weights."""

    point: np.ndarray
    cell: np.ndarray
    weight: np.ndarray
    n_cells: int
    nearest_only: int = 0

    def sums(self, values: np.ndarray):
        """Per-cell weighted sums of ``values`` (``(k, npts)``, NaN: no data) and their weights."""
        v = np.asarray(values, np.float64)
        v = v.reshape(-1, v.shape[-1])[:, self.point]
        num = np.zeros((v.shape[0], self.n_cells))
        den = np.zeros((v.shape[0], self.n_cells))
        for i in range(v.shape[0]):
            m = np.isfinite(v[i])
            num[i] = np.bincount(self.cell[m], weights=self.weight[m] * v[i][m], minlength=self.n_cells)
            den[i] = np.bincount(self.cell[m], weights=self.weight[m], minlength=self.n_cells)
        return num, den


def _nearest_index(axis: np.ndarray, values: np.ndarray, period: float | None = None) -> np.ndarray:
    axis = np.asarray(axis, np.float64)
    if period is not None:
        d = np.abs((values[:, None] - axis[None, :] + 0.5 * period) % period - 0.5 * period)
    else:
        d = np.abs(values[:, None] - axis[None, :])
    return np.argmin(d, axis=1)


def _grid_sampling(geom: CellGeometry, lat, lon) -> _Sampling:
    """The points of the grid ``lat x lon`` (degrees) in each cell's polygon; a cell holding no point
    (smaller than the grid spacing) takes the point nearest its centre."""
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    cell = sample_cells(geom, lat2.ravel(), lon2.ravel())
    inside = np.flatnonzero(cell >= 0)
    point, cell = inside, cell[inside]
    empty = np.flatnonzero(np.bincount(cell, minlength=geom.n_cells) == 0)
    if empty.size:
        i = _nearest_index(lat, np.rad2deg(geom.lat[empty]))
        j = _nearest_index(lon, np.rad2deg(geom.lon[empty]), 360.0)
        point = np.concatenate([point, i * lon.shape[0] + j])
        cell = np.concatenate([cell, empty])
    weight = np.cos(np.deg2rad(lat2.ravel()[point]))
    return _Sampling(point=point, cell=cell, weight=weight, n_cells=geom.n_cells, nearest_only=int(empty.size))


def cell_means(geom: CellGeometry, lat, lon, values) -> tuple[np.ndarray, np.ndarray]:
    """The cos(latitude)-weighted mean of ``values`` (``(ny, nx)`` or ``(nz, ny, nx)``, NaN: no data)
    over each cell's polygon, and the weight each mean had (0: no data; the mean is NaN there)."""
    s = _grid_sampling(geom, lat, lon)
    num, den = s.sums(np.asarray(values).reshape(-1, len(lat) * len(lon)))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    shape = np.asarray(values).shape[:-2] + (geom.n_cells,)
    return mean.reshape(shape), den.reshape(shape)


def _block_mean(lat, lon, elevation, block: int, *, rows: int = 512):
    """Blocks of ``block x block`` points: their centre, total cos-lat weight, wet weight and wet sum
    (in bands of ``rows`` blocks, so a 60 s global grid never sits in memory at double precision)."""
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    nby, nbx = lat.shape[0] // block, lon.shape[0] // block
    tot, wet_w, wet_sum = (np.empty((nby, nbx)) for _ in range(3))
    for r0 in range(0, nby, rows):
        r1 = min(nby, r0 + rows)
        z = np.asarray(elevation[r0 * block:r1 * block, :nbx * block], np.float64)
        w = np.cos(np.deg2rad(lat[r0 * block:r1 * block]))[:, None]
        wet = z < 0.0
        shape = (r1 - r0, block, nbx, block)
        tot[r0:r1] = np.broadcast_to(w, z.shape).reshape(shape).sum(axis=(1, 3))
        wet_w[r0:r1] = (w * wet).reshape(shape).sum(axis=(1, 3))
        wet_sum[r0:r1] = (w * np.where(wet, z, 0.0)).reshape(shape).sum(axis=(1, 3))
    blat = lat[:nby * block].reshape(-1, block).mean(axis=1)
    blon = lon[:nbx * block].reshape(-1, block).mean(axis=1)
    return blat, blon, tot, wet_w, wet_sum


def bathymetry_cell_means(geom: CellGeometry, bathymetry: Bathymetry, *, block: int = 4):
    """``(bottomDepthObserved, oceanFracObserved)``: each cell's mean depth (m, positive down) over its
    wet part (NaN without a wet point) and its wet area fraction (see the module's remapping note)."""
    blat, blon, tot, wet_w, wet_sum = _block_mean(bathymetry.lat, bathymetry.lon, bathymetry.elevation,
                                                  max(1, int(block)))
    s = _grid_sampling(geom, blat, blon)
    n = geom.n_cells
    t = np.bincount(s.cell, weights=tot.ravel()[s.point], minlength=n)
    ww = np.bincount(s.cell, weights=wet_w.ravel()[s.point], minlength=n)
    ws = np.bincount(s.cell, weights=wet_sum.ravel()[s.point], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = np.where(ww > 0, -ws / np.where(ww > 0, ww, 1.0), np.nan)
        frac = np.where(t > 0, ww / np.where(t > 0, t, 1.0), 0.0)
    return depth, frac


# ---------------------------------------------------------------- the mask for the culler


def ocean_cell_mask(*, cells_on_cell, n_edges_on_cell, landmask=None, bottom_depth_observed=None,
                    minimum_depth: float = DEFAULT_MINIMUM_DEPTH, one_based: bool = True) -> np.ndarray:
    """The cells to keep when culling to ocean (True: ocean), in the main connected ocean.

    With ``landmask`` (the hex atmosphere's, 1 land): its water cells (the coupled run culls with
    the atmosphere's mask, so the two components agree cell for cell; a cell the bathymetry calls
    land takes the minimum depth in :func:`build`). Without it: the cells whose
    ``bottom_depth_observed`` is deeper than ``minimum_depth``. Then the largest connected
    component (:func:`woof.hex.ocean_coupled.open_ocean_sea_mask`'s flood fill), which drops lakes
    and inland seas (``config_global_ocean_cull_inland_seas``)."""
    from woof.hex.ocean_coupled import open_ocean_sea_mask
    coc = np.asarray(cells_on_cell, np.int64)
    if not one_based:
        coc = coc + 1  # open_ocean_sea_mask takes MPAS's 1-based connectivity
    if landmask is not None:
        land = np.asarray(landmask).ravel()
    elif bottom_depth_observed is not None:
        depth = np.asarray(bottom_depth_observed, np.float64).ravel()
        land = ~(np.isfinite(depth) & (depth > minimum_depth))
    else:
        raise ValueError("ocean_cell_mask needs landmask or bottom_depth_observed")
    return open_ocean_sea_mask(land.astype(np.int32), cells_on_cell=coc, n_edges_on_cell=n_edges_on_cell)


# ---------------------------------------------------------------- vertical


def reference_levels(vertical_grid: str = "60layerPHC", n_levels: int | None = None,
                     depth: float | None = None) -> np.ndarray:
    """``refBottomDepth`` (m, n_levels) from v8.4.2's ``ocn_generate_vertical_grid`` (on the device):
    ``depth * interfaceLocations(k+1)``; ``depth`` defaults to the fixed grid's own bottom."""
    import cupy as cp

    from . import init_v842
    if n_levels is None:
        if vertical_grid not in init_v842.FIXED_GRID_LEVELS:
            _refuse("vertical_grid", vertical_grid, "a generated grid needs its level count", "n_levels")
        n_levels = init_v842.FIXED_GRID_LEVELS[vertical_grid]
    if depth is None:
        if vertical_grid not in GRID_DEPTH:
            _refuse("vertical_grid", vertical_grid, "a generated grid needs its depth", "depth (m)")
        depth = GRID_DEPTH[vertical_grid]
    il = cp.zeros(n_levels + 1, np.float64)
    init_v842.vertical_grid(vertical_grid, il)
    return np.float64(depth) * cp.asnumpy(il)[1:]


def minimum_levels(ref_bottom_depth, minimum_depth: float = DEFAULT_MINIMUM_DEPTH) -> int:
    """v8.4.2's ``minimum_levels`` (1-based): the first level deeper than ``minimum_depth``."""
    ref = np.asarray(ref_bottom_depth, np.float64)
    deeper = np.flatnonzero(ref > minimum_depth)
    if deeper.size == 0:
        _refuse("config_global_ocean_minimum_depth", minimum_depth, "no level is deeper (v8.4.2 leaves "
                "minimum_levels unset)", f"config_global_ocean_minimum_depth < {ref[-1]}")
    return int(deeper[0]) + 1


def model_topography(bottom_depth_observed, ref_bottom_depth, *, minimum_depth: float = DEFAULT_MINIMUM_DEPTH):
    """``ocn_init_setup_global_ocean_create_model_topo``'s cell loop for ocean cells:
    ``(bottomDepth, maxLevelCell)`` (``maxLevelCell`` 1-based). A cell without a depth (NaN) takes
    the minimum depth."""
    ref = np.asarray(ref_bottom_depth, np.float64)
    nl = ref.shape[0]
    kmin = minimum_levels(ref, minimum_depth)
    obs = np.asarray(bottom_depth_observed, np.float64)
    obs = np.where(np.isfinite(obs), obs, -np.inf)
    bd = np.maximum(obs, ref[kmin - 1])
    # the first k with refBottomDepth(k) >= bottomDepth; none: the bottom level, the grid's depth
    mlc = np.searchsorted(ref, bd, side="left") + 1
    deep = mlc > nl
    mlc = np.where(deep, nl, mlc).astype(np.int32)
    bd = np.where(deep, ref[nl - 1], bd)
    return bd, mlc


def smooth_topography(bottom_depth, max_level_cell, ref_bottom_depth, cells_on_cell, n_edges_on_cell):
    """``config_global_ocean_smooth_topography`` (on by default in v8.4.2's Registry): one Jacobi pass in
    which a cell deeper than all its neighbours is raised to one level below the deepest of them
    (``maxLevelCell = maxLevel + 1``, ``bottomDepth = refBottomDepth(maxLevel + 1)``). 0-based
    ``cells_on_cell`` (-1: none, v8.4.2's ``nCells+1`` whose ``maxLevelCell`` it sets to -1)."""
    bd = np.array(bottom_depth, np.float64, copy=True)
    mlc = np.asarray(max_level_cell, np.int32)
    coc = np.asarray(cells_on_cell, np.int64)
    ne = np.asarray(n_edges_on_cell, np.int64)
    valid = (np.arange(coc.shape[1])[None, :] < ne[:, None]) & (coc >= 0)
    neighbour = np.where(valid, mlc[np.maximum(coc, 0)], -1)
    deepest = np.maximum(neighbour.max(axis=1), 0)          # maxLevel starts at 0
    lower = deepest < mlc
    out = mlc.copy()
    out[lower] = deepest[lower] + 1
    bd[lower] = np.asarray(ref_bottom_depth, np.float64)[deepest[lower]]   # refBottomDepth(maxLevel + 1)
    return bd, out


def linear_vert(in_z, in_field, out_z, out_n=None) -> np.ndarray:
    """``ocn_init_interpolation_linear_vert(..., extrapolate=.false.)`` for many columns at once:
    ``in_z`` (nIn, decreasing, z up), ``in_field`` (nIn, ncol), ``out_z`` (nOut, ncol); ``out_n``
    (ncol) the levels each column fills (its ``maxLevelCell``), the rest NaN."""
    in_z = np.asarray(in_z, np.float64)
    f = np.asarray(in_field, np.float64)
    z = np.asarray(out_z, np.float64)
    n_in = in_z.shape[0]
    if f.ndim == 1:
        f = f[:, None]
    out = np.full(z.shape, np.nan)
    if n_in == 1:
        out[...] = f[0][None, :]
    else:
        depth = -in_z
        d = -z
        # z >= inZ(1): inK = 1, frac 0; z <= inZ(n): inK = n-1, frac 1; else the first inK with z >= inZ(inK+1)
        j = np.searchsorted(depth, d, side="left")
        k = np.clip(j - 1, 0, n_in - 2)
        top = z >= in_z[0]
        bottom = z <= in_z[n_in - 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = (z - in_z[k]) / (in_z[k + 1] - in_z[k])
        k = np.where(top, 0, np.where(bottom, n_in - 2, k))
        frac = np.where(top, 0.0, np.where(bottom, 1.0, frac))
        cols = np.arange(z.shape[1])[None, :]
        out = (1.0 - frac) * f[k, cols] + frac * f[k + 1, cols]
    if out_n is not None:
        lev = np.arange(z.shape[0])[:, None]
        out = np.where(lev < np.asarray(out_n)[None, :], out, np.nan)
    return out


# ---------------------------------------------------------------- land fill


def fill_missing(values, have, geom: CellGeometry, *, max_passes: int | None = None):
    """Fill the cells without data (``have`` False) of each level (``values``, ``(nz, n)``): neighbour
    means pass by pass, then the level above, then the nearest filled cell on the level (module doc).
    Returns the filled values and a count of the cells each stage filled."""
    v = np.array(values, np.float64, copy=True)
    h = np.array(have, bool, copy=True)
    nz, n = v.shape
    coc = geom.cells_on_cell
    used = (np.arange(coc.shape[1])[None, :] < geom.n_edges_on_cell[:, None]) & (coc >= 0)
    nb = np.where(used, coc, 0)
    counts = {"neighbours": 0, "above": 0, "nearest": 0}
    passes = 0
    while not h.all():
        hn = h[:, nb] & used[None]
        cnt = hn.sum(axis=2)
        grow = (~h) & (cnt > 0)
        if not grow.any() or (max_passes is not None and passes >= max_passes):
            break
        s = np.where(hn, v[:, nb], 0.0).sum(axis=2)
        v = np.where(grow, s / np.maximum(cnt, 1), v)
        h = h | grow
        counts["neighbours"] += int(grow.sum())
        passes += 1
    for k in range(1, nz):
        take = (~h[k]) & h[k - 1]
        v[k] = np.where(take, v[k - 1], v[k])
        h[k] |= take
        counts["above"] += int(take.sum())
    if not h.all():
        from scipy.spatial import cKDTree
        xyz = _xyz(geom.lat, geom.lon)
        for k in range(nz):
            miss = ~h[k]
            if not miss.any():
                continue
            if not h[k].any():
                raise ValueError(f"level {k}: the analysis has no water anywhere on the mesh")
            src = np.flatnonzero(h[k])
            _, i = cKDTree(xyz[src]).query(xyz[miss])
            v[k, miss] = v[k, src[i]]
            counts["nearest"] += int(miss.sum())
            h[k] = True
    return v, counts


# ---------------------------------------------------------------- potential temperature


def _atg(s, t, p):
    """UNESCO 1983 adiabatic temperature gradient (K/dbar), IPTS-68 ``t``."""
    ds = s - 35.0
    return ((((-2.1687e-16 * t + 1.8676e-14) * t - 4.6206e-13) * p
             + ((2.7759e-12 * t - 1.1351e-10) * ds + ((-5.4481e-14 * t + 8.733e-12) * t - 6.7795e-10) * t
                + 1.8741e-8)) * p
            + (-4.2393e-8 * t + 1.8932e-6) * ds + ((6.6228e-10 * t - 6.836e-8) * t + 8.5258e-6) * t + 3.5803e-5)


def theta_unesco(s, t68, p, pr=0.0):
    """UNESCO 1983 (Fofonoff and Millard) potential temperature (IPTS-68), the Runge-Kutta form:
    salinity ``s`` (psu), in-situ ``t68`` (degC), pressure ``p`` and reference ``pr`` (dbar)."""
    s, t0, p0 = (np.asarray(a, np.float64) for a in (s, t68, p))
    h = pr - p0
    xk = h * _atg(s, t0, p0)
    t = t0 + 0.5 * xk
    q = xk
    p1 = p0 + 0.5 * h
    xk = h * _atg(s, t, p1)
    t = t + 0.29289322 * (xk - q)
    q = 0.58578644 * xk + 0.121320344 * q
    xk = h * _atg(s, t, p1)
    t = t + 1.707106781 * (xk - q)
    q = 3.414213562 * xk - 4.121320344 * q
    xk = h * _atg(s, t, p0 + h)
    return t + (xk - 2.0 * q) / 6.0


def pressure_from_depth(depth, lat_deg):
    """Saunders (1981): pressure (dbar) at ``depth`` (m, positive down) and latitude (degrees)."""
    c1 = (5.92 + 5.25 * np.sin(np.deg2rad(lat_deg)) ** 2) * 1e-3
    return ((1.0 - c1) - np.sqrt((1.0 - c1) ** 2 - 8.84e-6 * np.asarray(depth, np.float64))) / 4.42e-6


def potential_temperature(salinity, temperature, depth, lat_deg):
    """In-situ ITS-90 temperature to potential temperature (ITS-90) referenced to the surface."""
    t68 = np.asarray(temperature, np.float64) * 1.00024
    return theta_unesco(salinity, t68, pressure_from_depth(depth, lat_deg), 0.0) / 1.00024


# ---------------------------------------------------------------- the build


@dataclass
class InitOptions:
    """The choices of :func:`build` (defaults: v8.4.2's Registry or the X1 decisions)."""

    vertical_grid: str = "60layerPHC"
    n_levels: int | None = None
    max_depth: float | None = None
    minimum_depth: float = DEFAULT_MINIMUM_DEPTH
    alter_ics_for_pbcs: bool = True
    pbc_alteration_type: str = "partial_cell"
    min_pbc_fraction: float = 0.10
    smooth_topography: bool = True
    ssh: str = "zero"
    velocity: str = "rest"
    potential: bool = True
    bathymetry_block: int = 4

    def check(self) -> None:
        if self.ssh not in SSH_CHOICES:
            _refuse("ssh", self.ssh, "not a choice", f"ssh one of {SSH_CHOICES}")
        if self.velocity not in VELOCITY_CHOICES:
            _refuse("velocity", self.velocity, "not a choice", f"velocity one of {VELOCITY_CHOICES}")

    def configs(self) -> dict:
        return {"config_alter_ICs_for_pbcs": self.alter_ics_for_pbcs,
                "config_pbc_alteration_type": self.pbc_alteration_type,
                "config_min_pbc_fraction": self.min_pbc_fraction}


def vertical_columns(bottom_depth, max_level_cell, ref_bottom_depth, *, options: InitOptions, ssh=None):
    """``ocn_init_vertical_grid(updateWithSSH=.false.)`` on the device: v8.4.2's partial bottom cells,
    then the layers. Returns host ``bottomDepth``, ``maxLevelCell``, ``layerThickness``,
    ``restingThickness``, ``zMid`` (``(n, nl)``)."""
    import cupy as cp

    from . import init_v842
    n = int(np.asarray(bottom_depth).shape[0])
    ref = cp.asarray(np.asarray(ref_bottom_depth, np.float64))
    nl = int(ref.shape[0])
    bd = cp.asarray(np.asarray(bottom_depth, np.float64))
    mlc = cp.asarray(np.asarray(max_level_cell, np.int32))
    init_v842.alter_bottom_depth_for_pbcs(bottom_depth=bd, max_level_cell=mlc, ref_bottom_depth=ref,
                                          configs=options.configs(), n=n)
    lt, zm, rest = (cp.zeros((n, nl), np.float64) for _ in range(3))
    dssh = None if ssh is None else cp.asarray(np.asarray(ssh, np.float64))
    init_v842.thickness_from_bottom_depth(layer_thickness=lt, z_mid=zm, ref_bottom_depth=ref, bottom_depth=bd,
                                          max_level_cell=mlc, n=n, resting_thickness=rest, ssh=dssh)
    return {"bottomDepth": cp.asnumpy(bd), "maxLevelCell": cp.asnumpy(mlc), "layerThickness": cp.asnumpy(lt),
            "restingThickness": cp.asnumpy(rest), "zMid": cp.asnumpy(zm)}


def _profiles(geom: CellGeometry, analysis: Analysis, sampling: _Sampling, name: str, *, fill: bool):
    """A 3-D analysis field cell-meaned on its own levels ``(nz, n)``, filled (or 0 where missing)."""
    data = getattr(analysis, name)
    nz = data.shape[0]
    num, den = sampling.sums(data.reshape(nz, -1))
    have = den > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(have, num / np.where(have, den, 1.0), 0.0)
    if not fill:
        return mean, {"cells_without_data": int((~have).sum())}
    filled, counts = fill_missing(mean, have, geom)
    return filled, counts


def build(geom: CellGeometry, bathymetry: Bathymetry, analysis: Analysis, *, options: InitOptions | None = None,
          edges: dict | None = None, bottom_depth_observed=None) -> dict:
    """The initial state on ``geom``'s cells (every cell ocean; host NumPy, 0-based cells).

    Returns ``refBottomDepth``, ``bottomDepthObserved``, ``oceanFracObserved``, ``bottomDepth``,
    ``maxLevelCell`` (1-based levels), ``layerThickness``, ``restingThickness``, ``zMid``,
    ``temperature``, ``salinity`` (``(n, nl)``, 0 below ``maxLevelCell``), ``ssh``, and with
    ``edges`` (``cellsOnEdge`` 0-based ``(ne, 2)``, -1: none; ``angleEdge``) ``normalVelocity``
    ``(ne, nl)``; plus ``report`` (counts and ranges).

    ``bottom_depth_observed`` (m per cell, positive down; NaN: no wet bathymetry) replaces the cell
    means, e.g. depths with critical passages at their sills and rx0 smoothing
    (:mod:`woof.hex.mpas_ocean.geography`); ``oceanFracObserved`` is still the bathymetry's."""
    options = options or InitOptions()
    options.check()
    ref = reference_levels(options.vertical_grid, options.n_levels, options.max_depth)
    nl = ref.shape[0]
    n = geom.n_cells
    obs, frac = bathymetry_cell_means(geom, bathymetry, block=options.bathymetry_block)
    if bottom_depth_observed is not None:
        given = np.asarray(bottom_depth_observed, np.float64).reshape(-1)
        if given.shape != obs.shape:
            raise ValueError(f"bottom_depth_observed has {given.size} cells, the mesh {obs.size}")
        obs = given
    kmin = minimum_levels(ref, options.minimum_depth)
    bd0, mlc0 = model_topography(obs, ref, minimum_depth=options.minimum_depth)
    smoothed = 0
    if options.smooth_topography:
        before = mlc0
        bd0, mlc0 = smooth_topography(bd0, mlc0, ref, geom.cells_on_cell, geom.n_edges_on_cell)
        smoothed = int((mlc0 != before).sum())
    report = {"cells": n, "levels": nl, "minimum_levels": kmin,
              "cells_without_wet_bathymetry": int((~np.isfinite(obs)).sum()),
              "cells_clamped_to_minimum_depth": int((~np.isfinite(obs) | (obs < ref[kmin - 1])).sum()),
              "cells_clamped_to_grid_bottom": int((np.isfinite(obs) & (obs > ref[-1])).sum()),
              "cells_smoothed": smoothed}
    sampling = _grid_sampling(geom, analysis.lat, analysis.lon)
    ssh = np.zeros(n)
    if options.ssh == "analysis":
        if analysis.ssh is None:
            _refuse("ssh", "analysis", "the analysis carries no ssh", "ssh='zero'")
        num, den = sampling.sums(analysis.ssh.reshape(1, -1))
        have = den[0] > 0
        mean = np.where(have, num[0] / np.where(have, den[0], 1.0), 0.0)
        mean, _ = fill_missing(mean[None], have[None], geom)
        mean = mean[0]
        ssh = mean - float(np.sum(mean * geom.area) / np.sum(geom.area))
    cols = vertical_columns(bd0, mlc0, ref, options=options, ssh=ssh if options.ssh == "analysis" else None)
    mlc = cols["maxLevelCell"]
    report["pbc_levels_removed"] = int((mlc0 - mlc).sum())
    in_z = -np.asarray(analysis.depth, np.float64)
    temp, tcounts = _profiles(geom, analysis, sampling, "temperature", fill=True)
    salt, scounts = _profiles(geom, analysis, sampling, "salinity", fill=True)
    report["temperature_fill"], report["salinity_fill"] = tcounts, scounts
    if options.potential and analysis.temperature_kind == "in_situ":
        temp = potential_temperature(salt, temp, np.asarray(analysis.depth)[:, None], np.rad2deg(geom.lat)[None, :])
        report["temperature"] = "potential (from in-situ, UNESCO 1983)"
    else:
        report["temperature"] = analysis.temperature_kind
    zmid = cols["zMid"].T
    t = linear_vert(in_z, temp, zmid, mlc).T
    s = linear_vert(in_z, salt, zmid, mlc).T
    t, s = np.nan_to_num(t, nan=0.0), np.nan_to_num(s, nan=0.0)
    out = {"refBottomDepth": ref, "bottomDepthObserved": obs, "oceanFracObserved": frac, "ssh": ssh,
           "temperature": t, "salinity": s, **cols}
    if options.velocity == "analysis":
        if analysis.u is None or analysis.v is None or edges is None:
            _refuse("velocity", "analysis", "it needs the analysis' u, v and the mesh's edges", "velocity='rest'")
        uc, _ = _profiles(geom, analysis, sampling, "u", fill=False)
        vc, _ = _profiles(geom, analysis, sampling, "v", fill=False)
        uz = np.nan_to_num(linear_vert(in_z, uc, zmid, mlc), nan=0.0).T
        vz = np.nan_to_num(linear_vert(in_z, vc, zmid, mlc), nan=0.0).T
        out["normalVelocity"] = edge_normal_velocity(uz, vz, mlc, edges["cellsOnEdge"], edges["angleEdge"])
    elif edges is not None:
        out["normalVelocity"] = np.zeros((np.asarray(edges["cellsOnEdge"]).shape[0], nl))
    report["temperature_range"] = _range(t, mlc)
    report["salinity_range"] = _range(s, mlc)
    report["bottom_depth_range"] = [float(cols["bottomDepth"].min()), float(cols["bottomDepth"].max())]
    out["report"] = report
    return out


def _range(a, mlc):
    lev = np.arange(a.shape[1])[None, :] < np.asarray(mlc)[:, None]
    v = a[lev]
    return [float(v.min()), float(v.max())] if v.size else [math.nan, math.nan]


def edge_normal_velocity(u, v, max_level_cell, cells_on_edge, angle_edge):
    """Cell-centre east/north velocity ``(n, nl)`` to edge normal velocity ``(ne, nl)``: the two cells'
    mean on the levels both have (``maxLevelEdgeTop``), projected on the edge normal; 0 elsewhere."""
    coe = np.asarray(cells_on_edge, np.int64)
    c1, c2 = coe[:, 0], coe[:, 1]
    both = (c1 >= 0) & (c2 >= 0)
    a, b = np.where(both, c1, 0), np.where(both, c2, 0)
    mlc = np.asarray(max_level_cell)
    top = np.where(both, np.minimum(mlc[a], mlc[b]), 0)
    lev = np.arange(u.shape[1])[None, :] < top[:, None]
    ang = np.asarray(angle_edge, np.float64)[:, None]
    un = 0.5 * (u[a] + u[b]) * np.cos(ang) + 0.5 * (v[a] + v[b]) * np.sin(ang)
    return np.where(lev, un, 0.0)


def coriolis(lat) -> np.ndarray:
    """2 omega sin(lat) (``lat`` in radians)."""
    return 2.0 * OMEGA * np.sin(np.asarray(lat, np.float64))


# ---------------------------------------------------------------- the file


#: the mesh lengths (x R) and areas (x R^2) a unit-sphere grid is scaled by
_LENGTHS = ("xCell", "yCell", "zCell", "xEdge", "yEdge", "zEdge", "xVertex", "yVertex", "zVertex", "dcEdge",
            "dvEdge")
_AREAS = ("areaCell", "areaTriangle", "kiteAreasOnVertex")


def scale_mesh(mesh: dict, factor: float) -> None:
    """A unit-sphere mesh's lengths and areas to a sphere of radius ``factor`` (in place)."""
    for name in _LENGTHS:
        if mesh.get(name) is not None:
            mesh[name] = mesh[name] * factor
    for name in _AREAS:
        if mesh.get(name) is not None:
            mesh[name] = mesh[name] * factor * factor


def build_init_file(*, mesh_path, bathymetry: Bathymetry, analysis: Analysis, out_path, start_time: str,
                    options: InitOptions | None = None, sphere_radius: float | None = None,
                    bottom_depth_observed=None, coupled_from=None) -> dict:
    """Read the (culled, ocean-only) MPAS mesh ``mesh_path``, :func:`build` the state, and write the
    MPAS-Ocean init file ``out_path`` (the mesh and ``input`` streams' fields, real(8), one ``Time``
    record at ``start_time``, 'YYYY-MM-DD_hh:mm:ss'). A unit-sphere mesh (an MPAS-A grid) is scaled to
    ``sphere_radius`` (default MPAS-A's 6371229 m); a mesh already on a sphere keeps its radius.
    ``bottom_depth_observed`` as :func:`build`'s. ``coupled_from``: an earlier coupled init on the same
    culled mesh (:func:`build_coupled_ocean`'s); its cell map and runoff map are carried into the new init
    (:func:`carry_coupled_variables`), so a rebuild (another analysis or start) needs no culling again.
    Returns the build's report."""
    from . import init_v842, stream_io_v842
    options = options or InitOptions()
    options.check()
    nl = options.n_levels or init_v842.FIXED_GRID_LEVELS.get(options.vertical_grid)
    config = stream_io_v842.default_config()
    config["config_start_time"] = start_time
    pools, geometry = stream_io_v842.read_input(mesh_path, config=config, precision="r8", n_vert_levels=nl)
    if not geometry["mesh:on_a_sphere"]:
        _refuse("on_a_sphere", False, "the global ocean configuration needs a spherical mesh (v8.4.2 stops)",
                "a spherical MPAS mesh")
    m = pools["mesh"]
    radius = float(geometry["mesh:sphere_radius"])
    if radius < 1.0e3:
        target = MPAS_A_SPHERE_RADIUS if sphere_radius is None else float(sphere_radius)
        scale_mesh(m, target / radius)
        geometry["mesh:sphere_radius"] = target
    elif sphere_radius is not None and float(sphere_radius) != radius:
        _refuse("sphere_radius", sphere_radius, f"the mesh is on a sphere of {radius} m already",
                "sphere_radius=None")
    n, ne = int(m["nCells"]), int(m["nEdges"])
    geom = CellGeometry.from_pools(m)
    coe = np.asarray(m["cellsOnEdge"])[:ne].astype(np.int64) - 1
    coe[(coe < 0) | (coe >= n)] = -1
    edges = {"cellsOnEdge": coe, "angleEdge": np.asarray(m["angleEdge"])[:ne]}
    fields = build(geom, bathymetry, analysis, options=options, edges=edges,
                   bottom_depth_observed=bottom_depth_observed)
    m["bottomDepth"][:n] = fields["bottomDepth"]
    m["maxLevelCell"][:n] = fields["maxLevelCell"]
    m["refBottomDepth"][:] = fields["refBottomDepth"]
    pools["verticalMesh"]["restingThickness"][:n] = fields["restingThickness"]
    pools["state"]["layerThickness"][:n] = fields["layerThickness"]
    pools["state"]["normalVelocity"][:ne] = fields["normalVelocity"]
    if pools["state"].get("ssh") is not None:
        pools["state"]["ssh"][:n] = fields["ssh"]
    tr = pools["tracers"]
    tr["activeTracers"][:n, :, int(tr["index_temperature"]) - 1] = fields["temperature"]
    tr["activeTracers"][:n, :, int(tr["index_salinity"]) - 1] = fields["salinity"]
    for name, lat in (("fCell", "latCell"), ("fEdge", "latEdge"), ("fVertex", "latVertex")):
        if not np.any(np.asarray(m[name])):
            m[name][...] = coriolis(m[lat])
    attributes = {"on_a_sphere": "YES", "sphere_radius": float(geometry["mesh:sphere_radius"]),
                  "is_periodic": "NO", "x_period": 0.0, "y_period": 0.0, "mesh_spec": "1.1",
                  "model_name": "woof hex ocean init", "core_name": "ocean", "version": "8.4.2",
                  "config_init_configuration": "global_ocean (woof global_init_v842)",
                  "bathymetry_source": bathymetry.source, "analysis_source": analysis.source,
                  "vertical_grid": options.vertical_grid, "init_ssh": options.ssh, "init_velocity": options.velocity}
    stream_io_v842.write_output(Path(out_path), pools=pools, members=[("stream", "input")], attributes=attributes,
                                config=config)
    report = dict(fields["report"])
    report["sphere_radius"] = float(geometry["mesh:sphere_radius"])
    report["out"] = str(out_path)
    if coupled_from is not None:
        report["coupled_from"] = carry_coupled_variables(coupled_from, out_path)
    return report


def carry_coupled_variables(source, target) -> list[str]:
    """Copy the coupled ocean's WOOF variables (the cell map, its atmosphere cell count, the runoff map) from
    the init ``source`` into the init ``target`` built on the same culled mesh; refused when the two inits'
    ``areaCell`` differ in any word or ``source`` carries no cell map. Returns the variables copied."""
    from woof.hex.coupled import runoff_map
    from woof.hex.coupled.hex_atmosphere import CELL_MAP_ATTRIBUTE, CELL_MAP_VARIABLE

    from . import stream_io_v842
    names = (CELL_MAP_VARIABLE, runoff_map.SOURCE_VARIABLE, runoff_map.TARGET_VARIABLE, runoff_map.AREA_VARIABLE)
    _, attributes, listed, data, _ = stream_io_v842._load_model(source)
    if CELL_MAP_VARIABLE not in data or CELL_MAP_ATTRIBUTE not in attributes:
        _refuse("coupled_from", str(source), f"it carries no {CELL_MAP_VARIABLE} / {CELL_MAP_ATTRIBUTE}",
                "a coupled init from build_coupled_ocean")
    built, _, _ = stream_io_v842.read_mesh_file(target, ("areaCell",))
    if not np.array_equal(np.asarray(data["areaCell"]).reshape(-1), np.asarray(built["areaCell"]).reshape(-1)):
        _refuse("coupled_from", str(source), "its areaCell is not the new init's word for word (another mesh)",
                "a coupled init on the same culled mesh")
    variables = {name: (dims, data[name], attrs) for name, _, dims, attrs in listed if name in names}
    stream_io_v842.append_variables(target, variables, {CELL_MAP_ATTRIBUTE: attributes[CELL_MAP_ATTRIBUTE]})
    return sorted(variables)


# ---------------------------------------------------------------- the coupled ocean (X1)


def coupled_keep_mask(*, cells_on_cell, n_edges_on_cell, landmask, xice, keep_sea_ice: bool = False) -> np.ndarray:
    """The atmosphere cells the coupled ocean takes (X1): the atmosphere's ice-free water (``landmask == 0``
    and ``xice == 0``: the coupled mode has no sea ice until X3) connected to its main body
    (:func:`ocean_cell_mask`, the ice counted as land). The ice goes out before the connectivity, so no kept
    cell is a pocket cut off by ice: such a cell would have no ocean neighbour, and v8.4.2's topography
    smoothing would leave it one level deep, which its advection refuses. Every other cell stays the
    atmosphere's alone, its surface as before.

    ``keep_sea_ice`` (X3, opt-in: the coupled run carries the sea ice): the iced water is the ocean's too,
    under the coupled sea ice (:mod:`woof.hex.coupled.seaice_start`); the mask is then the water connected to
    the main body, ice or not."""
    iced = np.asarray(xice, dtype=np.float64).reshape(-1) != 0.0
    if keep_sea_ice:
        iced = np.zeros_like(iced)
    land = np.where(iced, 1, np.asarray(landmask).reshape(-1))
    keep = ocean_cell_mask(cells_on_cell=cells_on_cell, n_edges_on_cell=n_edges_on_cell, landmask=land)
    return np.asarray(keep, dtype=bool) & ~iced


def runoff_variables(*, mesh: dict, cell_to_old, landmask, init_path, sphere_radius: float,
                     grid_radius: float) -> dict:
    """The coupled ocean's land-runoff map (:func:`woof.hex.coupled.runoff_map.variables`): each atmosphere land
    cell to its nearest ocean cell, with the land cells' areas in the ocean's units, scaled as
    :func:`build_init_file` scales the grid (:func:`scale_mesh`'s arithmetic on the same words), checked against
    the built init's own ``areaCell`` word for word on the ocean cells."""
    from woof.hex.coupled import runoff_map

    from . import stream_io_v842
    area = np.asarray(mesh["areaCell"], dtype=np.float64).reshape(-1)
    if not grid_radius > 0.0:
        raise ValueError(f"the atmosphere grid's sphere_radius is {grid_radius!r}: the runoff map cannot scale "
                         "its land areas (the grid file must carry sphere_radius)")
    if grid_radius < 1.0e3:
        factor = sphere_radius / grid_radius
        area = area * factor * factor
    built, _, _ = stream_io_v842.read_mesh_file(init_path, ("areaCell",))
    ocean_area = np.asarray(built["areaCell"], dtype=np.float64).reshape(-1)
    cells = np.asarray(cell_to_old, dtype=np.int64).reshape(-1)
    if not np.array_equal(area[cells], ocean_area[: cells.size]):
        _refuse("atm_grid", "areaCell", "the land cells' areas could not be put in the ocean's units word for word "
                "(the ocean's areaCell is not the grid's, scaled)", "the grid the ocean was culled from")
    return runoff_map.variables(cells_on_cell=mesh["cellsOnCell"], n_edges_on_cell=mesh["nEdgesOnCell"],
                                landmask=landmask, ocean_cells=cells, source_area=area)


def build_coupled_ocean(*, atm_grid, atm_init, out_dir, bathymetry: Bathymetry, analysis: Analysis,
                        start_time: str | None = None, options: InitOptions | None = None,
                        name: str | None = None, keep_sea_ice: bool = False, moving_reference=None) -> dict:
    """The ocean ``--ocean-mode mpas-ocean`` runs under the hex atmosphere: the atmosphere's mesh
    ``atm_grid`` culled to :func:`coupled_keep_mask` (from ``atm_init``'s ``landmask`` and ``xice``) by
    :mod:`.cull_v842` (MpasCellCuller.x word for word), then :func:`build_init_file` on it, then the cell
    map (per ocean cell its atmosphere cell, 0-based, and the atmosphere's cell count) written into the init
    (:data:`woof.hex.coupled.hex_atmosphere.CELL_MAP_VARIABLE`), so the door's ``--mpas-ocean-init`` file
    carries its own copy mapper. ``start_time`` defaults to the atmosphere init's ``xtime``. Writes
    ``<name>.ocean_mesh.nc``, ``<name>.ocean.init.nc`` and ``cellMapBackward.txt`` in ``out_dir``; returns
    the build's report with the paths and the cull's counts.

    ``moving_reference`` (a :class:`woof.hex.mpas_ocean.moving.ReferenceDepths`; a moving run's member, plan
    M2): the moving region's geometry master (:func:`woof.hex.mpas_ocean.moving.moving_master`), every ocean
    cell's depth its exact-overlap mean of the reference over the atmosphere cell it is, and
    ``min_pbc_fraction`` 0, so members rest at one volume (M1c). None (the default): the raster's cell
    means and ``options`` as given."""
    from woof.hex.coupled import runoff_map
    from woof.hex.coupled.hex_atmosphere import CELL_MAP_ATTRIBUTE, CELL_MAP_VARIABLE

    from . import cull_v842, stream_io_v842
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or Path(atm_grid).name.removesuffix(".nc").removesuffix(".grid")
    mesh, attributes = cull_v842.read_mesh(atm_grid)
    v, _, _ = stream_io_v842.read_mesh_file(atm_init, ("landmask", "xice", "xtime"))
    n_atm = int(np.asarray(mesh["nEdgesOnCell"]).shape[0])
    xice = np.asarray(v["xice"])
    xice = xice[0] if xice.ndim == 2 else xice
    landmask = np.asarray(v["landmask"]).reshape(-1)
    if landmask.shape[0] != n_atm or xice.shape[0] != n_atm:
        _refuse("atm_init", str(atm_init), f"its cells are not the grid's {n_atm}", "the grid's own init")
    if start_time is None:
        start_time = b"".join(np.asarray(v["xtime"])[0].tolist()).decode("ascii").strip()
    water = ocean_cell_mask(cells_on_cell=mesh["cellsOnCell"], n_edges_on_cell=mesh["nEdgesOnCell"],
                            landmask=landmask)
    keep = coupled_keep_mask(cells_on_cell=mesh["cellsOnCell"], n_edges_on_cell=mesh["nEdgesOnCell"],
                             landmask=landmask, xice=xice, keep_sea_ice=keep_sea_ice)
    culled = cull_v842.cull_mesh(mesh, (~keep).astype(np.int32), attributes=attributes)
    mesh_path = out_dir / f"{name}.ocean_mesh.nc"
    init_path = out_dir / f"{name}.ocean.init.nc"
    for path in (mesh_path, init_path):
        path.unlink(missing_ok=True)
    cull_v842.write_culled_mesh(mesh_path, culled, cell_maps=True)
    observed = None
    if moving_reference is not None:
        from types import SimpleNamespace

        from woof.hex.hydro_remap import mesh_cells

        from . import moving as mv
        master = mv.moving_master(bathymetry, options, reference=moving_reference)
        options = master.options
        poly = {k: np.asarray(mesh[k]) for k in ("latCell", "lonCell", "latVertex", "lonVertex", "nEdgesOnCell")}
        poly["verticesOnCell"] = np.asarray(mesh["verticesOnCell"]).astype(np.int64) - 1
        cells = mesh_cells(SimpleNamespace(arrays=poly, n_cells=n_atm, attrs={}),
                           radius_m=float(moving_reference.cells.radius_m))
        observed = mv.overlap_depths(moving_reference, cells)[np.asarray(culled.cell_to_old, np.int64)]
    report = build_init_file(mesh_path=mesh_path, bathymetry=bathymetry, analysis=analysis, out_path=init_path,
                             start_time=start_time, options=options, bottom_depth_observed=observed)
    if moving_reference is not None:
        report["geometry_master"] = master.summary()
    built, _, _ = stream_io_v842.read_mesh_file(init_path, ("maxLevelCell",))
    shallow = int((np.asarray(built["maxLevelCell"]).reshape(-1) < 2).sum())
    if shallow:
        _refuse("atm_init", str(atm_init), f"{shallow} ocean cells came out one level deep (v8.4.2's advection "
                "refuses maxLevelCell = 1)", "a keep mask whose every cell has an ocean neighbour")
    routing = runoff_variables(mesh=mesh, cell_to_old=culled.cell_to_old, landmask=landmask, init_path=init_path,
                               sphere_radius=float(report["sphere_radius"]), grid_radius=float(
                                   attributes.get("sphere_radius", 0.0) or 0.0))
    stream_io_v842.append_variables(init_path, {CELL_MAP_VARIABLE: (
        ("nCells",), culled.cell_to_old.astype(np.int32),
        {"long_name": "the atmosphere mesh's cell (0-based) under each ocean cell (cellMapBackward)",
         "atmosphere_grid": Path(atm_grid).name}), **routing}, {CELL_MAP_ATTRIBUTE: np.int32(n_atm)})
    report.update(runoff_sources=int(routing[runoff_map.SOURCE_VARIABLE][1].size) if routing else 0,
                  runoff_targets=int(np.unique(routing[runoff_map.TARGET_VARIABLE][1]).size) if routing else 0)
    report.update(mesh=str(mesh_path), init=str(init_path), atmosphere_cells=n_atm,
                  ocean_cells=int(culled.cell_to_old.size), connected_water_cells=int(water.sum()),
                  dropped_for_sea_ice=int((water & ~keep).sum()), start_time=start_time)
    return report


def _cache_dir(raw=None) -> Path:
    import os
    return Path(raw or os.environ.get("WOOF_MPAS_OCEAN_INIT_CACHE") or Path.home() / ".cache/woof/mpas_ocean_init")


def _moving_reference(grid: Path, bathymetry_path: Path, bathymetry: Bathymetry, out_dir: Path):
    """The moving family's :class:`~woof.hex.mpas_ocean.moving.ReferenceDepths`, its tile depths kept in
    ``out_dir`` (every member of a family is built there; the depths are the costly part) and used again while
    the reference grid and the bathymetry file are the same (path, size and modification time)."""
    import json
    import os

    from .moving import ReferenceDepths
    key = json.dumps([[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in (grid, bathymetry_path)])
    cache = out_dir / f"{grid.name}.reference-depths.npz"
    if cache.is_file():
        with np.load(cache) as f:
            if str(f["key"]) == key:
                return ReferenceDepths.from_grid(grid, None, depths=np.asarray(f["depth"], np.float64))
    reference = ReferenceDepths.from_grid(grid, bathymetry)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(f".{os.getpid()}.partial.npz")
    np.savez(partial, key=np.asarray(key), depth=reference.depth)
    partial.replace(cache)
    return reference


def main(argv=None) -> int:
    """``python -m woof.hex.mpas_ocean.global_init_v842 --atm-grid G --atm-init I --out-dir D``: the coupled
    ocean (:func:`build_coupled_ocean`) from the cached ETOPO 2022 and HYCOM GOFS 3.1 npz files
    (``tools/fetch_mpas_ocean_init_data.py``)."""
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m woof.hex.mpas_ocean.global_init_v842",
                                 description="Cull a hex atmosphere mesh to its ice-free connected ocean and "
                                             "build the MPAS-Ocean init (with its cell map) for "
                                             "--ocean-mode mpas-ocean.")
    ap.add_argument("--atm-grid", required=True, help="the atmosphere's MPAS grid (e.g. x1.40962.grid.nc)")
    ap.add_argument("--atm-init", required=True, help="the atmosphere's init on that grid (landmask, xice)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache", default=None, help="the fetch tool's cache (default $WOOF_MPAS_OCEAN_INIT_CACHE "
                                                  "or ~/.cache/woof/mpas_ocean_init)")
    ap.add_argument("--bathymetry", default=None, help="default <cache>/etopo/etopo2022_60s_surface.npz")
    ap.add_argument("--analysis", default=None, help="default the newest <cache>/hycom/gofs31_*.npz")
    ap.add_argument("--start-time", default=None, help="default the atmosphere init's xtime")
    ap.add_argument("--name", default=None)
    ap.add_argument("--ssh", choices=SSH_CHOICES, default="zero")
    ap.add_argument("--velocity", choices=VELOCITY_CHOICES, default="rest")
    ap.add_argument("--vertical-grid", default="60layerPHC")
    ap.add_argument("--keep-sea-ice", action="store_true",
                    help="keep the iced water in the ocean (X3: for a coupled run with sea ice)")
    ap.add_argument("--moving-reference", default=None, metavar="GRID",
                    help="a moving run's member (plan M2): cell depths are exact-overlap means of this reference "
                         "MPAS grid's cells, min_pbc_fraction 0 (the moving region's geometry master)")
    a = ap.parse_args(argv)
    cache = _cache_dir(a.cache)
    bathy = Path(a.bathymetry) if a.bathymetry else cache / "etopo" / "etopo2022_60s_surface.npz"
    if a.analysis:
        analysis = Path(a.analysis)
    else:
        found = sorted((cache / "hycom").glob("gofs31_*.npz"))
        if not found:
            ap.error(f"no HYCOM npz in {cache / 'hycom'}: run tools/fetch_mpas_ocean_init_data.py first")
        analysis = found[-1]
    bathymetry = load_bathymetry(bathy)
    reference = None
    if a.moving_reference:
        reference = _moving_reference(Path(a.moving_reference), bathy, bathymetry, Path(a.out_dir))
    report = build_coupled_ocean(atm_grid=a.atm_grid, atm_init=a.atm_init, out_dir=a.out_dir,
                                 bathymetry=bathymetry, analysis=load_analysis(analysis), moving_reference=reference,
                                 start_time=a.start_time, name=a.name, keep_sea_ice=a.keep_sea_ice,
                                 options=InitOptions(vertical_grid=a.vertical_grid, ssh=a.ssh, velocity=a.velocity))
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
