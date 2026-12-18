"""A moving high-resolution ocean region (plan M1, woof-original): an ocean member's geometry from one
master, and its state carried across a move by a conservative remap.

DESIGN (plan section 2.4, option A: band remesh plus conservative remap, the ocean on the atmosphere
member's geometry):

* **Geometry master** (:class:`GeometryMaster`, :func:`member_columns`). One immutable bathymetry plus
  the reference levels and the init options. A member's ``bottomDepth``, ``maxLevelCell`` and resting
  (partial-bottom-cell) thicknesses follow from it deterministically (the global init's own cell means,
  model topography and v8.4.2's ``ocn_init_vertical_grid``), so moving back reproduces the same columns
  bit for bit and far-field cells, whose generators are frozen, are untouched.

* **The remap** (:func:`remap_state`), in the z* frame (a common ``refBottomDepth``, so a donor's level
  ``k`` is the target's level ``k``), every sum in one fixed order (``moving.cu``; host sums are
  correctly rounded, :func:`_fsum`, so every backend and host gives the same words):

  1. *Copies*: a target cell with the same column as its only donor, which overlaps nothing else, is
     copied bit for bit (:func:`identical_columns`): the far field, whose generators are frozen
     (with ``reconcile='ocean'`` their thicknesses and ssh then take the ocean-wide offset; tracers and
     velocity stay word for word).
  2. *Level stacking* (the band): per target cell and level, the donor layer volumes
     ``sum_j w_ij h_jk`` and contents ``sum_j w_ij h_jk f_jk`` over the first-order spherical overlap
     ``w`` (:class:`woof.hex.moving_remap.ConservativeMap`, m^2), donors wet at ``k`` only. ``f`` is every
     tracer and the three Cartesian components of the cell velocity.
  3. *The level*: a target wet level takes the concentration ``content / volume`` of its donors' level
     (monotone, and a horizontally uniform level stays uniform); a wet level no donor reaches (a deeper
     target bottom) takes the level above's (counted, ``new_wet_levels``). Its thickness is the target's
     geometry, ``restingThickness (1 + ssh / H)``, with ``ssh`` the area-weighted donor ssh plus one
     band-wide offset that makes the total volume exact.
  4. *Content*: the volume a level holds now follows the target's geometry, so each tracer's content
     is restored by a monotone fixer, ``f + lambda (bound - f)`` over the band's wet levels, ``bound`` each
     cell's own donors' max at the level (content missing) or min (in excess) (M1b, ``ocn_move_range``),
     so a cell stays within the range of the water it was made of; where that cannot restore the content,
     the band's donor range (M1a); ``lambda`` in [0, 1] or the move is refused. The receipt names the bound.

  Coastline change: a donor's ocean area that falls on target land is given to the donor's other
  ocean overlaps (columns of ``w`` rescaled to the donor's area), and a donor wholly under new land to
  the nearest target ocean cell; the area moved is in the receipt.

* **SSH reconciliation**: bathymetry that differs between the members makes the band hold a different
  resting volume; the difference is the band's ssh offset, refused beyond ``ssh_band_threshold_m``
  (default 1 mm). The area-weighted rms ssh change over the ocean is in the receipt. ``reconcile='ocean'``
  (M1b, opt-in) spreads the difference over the whole ocean instead, so no ssh step forms at the band's
  edge (the copies' layers stretch by it, as z* does); the moving ocean region
  (``woof.verify.mpas_ocean_moving``) uses it by default, since with real relief the members' partial bottom
  cells (``min_pbc_fraction``) and cell-mean sampling leave band offsets of centimetres to decimetres. The
  global mean's shift is in every receipt; :func:`ssh_drift_check` totals it over a run (bounded by the
  members' disagreement, not a walk) and warns beyond ``DEFAULT_SSH_DRIFT_WARN_M`` (1 cm).

* **The model's pools** (M1b, :func:`move_pools`): a running member's state onto the next member's init
  pools, edges between two copied cells copied bit for bit, the divergence correction confined to the
  cells that are not copies (:func:`divergence_correction`'s ``active``); the target then starts as from
  an init file. ``woof.verify.mpas_ocean_moving`` runs the ocean on a moving family with it.

* **Velocity**: the cell vectors (a least-squares reconstruction from the edges'
  ``normalVelocity``, :func:`cell_vectors`) ride the remap as momentum content; the target's edges take
  the mean of their two wet cells' vectors along the edge normal (:func:`edge_velocity`), and a
  barotropic potential is solved once (:func:`divergence_correction`, a sparse SPD solve on the host,
  deterministic) so the target's barotropic transport divergence matches the donors' remapped one
  (zero for a state at rest). Vorticity and the parameterisations' state are diagnosed afterwards.

* **Receipts** (:func:`conservation`): volume, heat (``sum rho0 cp T V``), salt and every tracer
  content, before and after, summed in a fixed order; the relative changes; tracer ranges (monotone);
  the weight, geometry and mask fingerprints.

Gates (``tests/test_mpas_ocean_moving.py``): G-M1 conservation to 1e-14 relative at r8 and monotone
tracers; G-M2 a state at rest stays at rest across 20 random moves; reversibility (A -> B -> A gives
the same geometry bit for bit). Moves are woof-original and opt-in; nothing here changes a default
numeric result or exact mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import math
from importlib.resources import files
from typing import Any, Mapping

import numpy as np

from .tend_v842 import COMPILE_OPTIONS, launch_options

#: MPAS-Ocean constants (``config_density0``, ``config_specific_heat_sea_water`` defaults, v8.4.2).
RHO0 = 1026.0
CP_SEA_WATER = 3.996e3
DEFAULT_SSH_BAND_THRESHOLD_M = 1.0e-3
#: the global mean ssh's total shift over a run's moves beyond which :func:`ssh_drift_check` warns (m)
DEFAULT_SSH_DRIFT_WARN_M = 1.0e-2
_BLOCK = 128


class MoveRefusal(ValueError):
    """A move this module will not make (a broken map, a column without donors, an ssh jump)."""


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------


@dataclass
class Columns:
    """An ocean member's columns (host, 0-based cells): ``area`` (m^2), ``bottom_depth`` (m),
    ``max_level`` (``maxLevelCell``, 1-based count of wet levels), ``resting`` ``(n, nl)`` (m)."""

    area: np.ndarray
    bottom_depth: np.ndarray
    max_level: np.ndarray
    resting: np.ndarray

    @property
    def n(self) -> int:
        return int(self.area.shape[0])

    @property
    def levels(self) -> int:
        return int(self.resting.shape[1])

    def fingerprint(self) -> str:
        h = hashlib.sha256(b"woof-hex.ocean-columns.v1\0")
        for a in (self.area, self.bottom_depth, self.max_level, self.resting):
            a = np.ascontiguousarray(a)
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class ReferenceDepths:
    """A fixed fine tiling of the sphere with a depth per tile (M1c): ``cells``
    (:class:`woof.hex.moving_remap.SphericalCells`), ``depth`` (m, positive down; NaN: land).

    A member cell's depth is the overlap-weighted mean of the tiles it covers (:func:`overlap_depths`),
    the overlaps exact spherical polygon areas, so ``area * depth`` summed over any set of cells is the
    tiles' volume over their union whatever the cells' shapes: two members rest at the same volume
    over the region where they differ (open ocean, before partial bottom cells)."""

    cells: Any
    depth: np.ndarray

    @classmethod
    def from_grid(cls, grid, bathymetry, *, block: int = 4, radius_m: float = 6371229.0,
                  depths=None) -> "ReferenceDepths":
        """A reference from an MPAS grid file (any spacing; its cells' bathymetry means, as the init's, or
        ``depths`` when given: the same grid's tile depths computed before)."""
        from types import SimpleNamespace

        from netCDF4 import Dataset

        from ..hydro_remap import mesh_cells
        from . import global_init_v842 as gi
        names = ("latCell", "lonCell", "nEdgesOnCell", "cellsOnCell", "verticesOnCell", "areaCell", "latVertex",
                 "lonVertex")
        with Dataset(grid) as ds:
            arrays = {k: np.asarray(ds.variables[k][:]) for k in names}
        if depths is None:
            depth, _ = gi.bathymetry_cell_means(gi.CellGeometry.from_arrays(arrays, one_based=True), bathymetry,
                                                block=block)
        else:
            depth = np.asarray(depths, np.float64).reshape(-1)
            if depth.shape[0] != arrays["latCell"].shape[0]:
                raise MoveRefusal(f"{depth.shape[0]} tile depths for a reference grid of {arrays['latCell'].shape[0]}")
        # polygon areas on ``radius_m`` (the file's areaCell may be on another sphere)
        poly = {k: v for k, v in arrays.items() if k != "areaCell"}
        poly["verticesOnCell"] = arrays["verticesOnCell"].astype(np.int64) - 1
        cells = mesh_cells(SimpleNamespace(arrays=poly, n_cells=len(arrays["latCell"]), attrs={}), radius_m=radius_m)
        return cls(cells=cells, depth=np.asarray(depth, np.float64))


def overlap_depths(reference: ReferenceDepths, cells) -> np.ndarray:
    """Each of ``cells``' (:class:`~woof.hex.moving_remap.SphericalCells`) wet mean depth over the
    reference tiles it overlaps, weighted by the exact overlap areas (NaN: no wet tile). ``cells`` must
    tile the whole sphere, as the reference does (a culled mesh is refused)."""
    from ..moving_remap import ConservativeMap

    try:
        ov = ConservativeMap.build(reference.cells, cells).overlap.tocsr()
    except ValueError as exc:
        raise MoveRefusal(f"reference depths need a member that tiles the sphere as the reference does: {exc}") \
            from exc
    wet = np.isfinite(reference.depth)
    num = ov @ np.where(wet, reference.depth, 0.0)
    den = ov @ wet.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


@dataclass(frozen=True)
class GeometryMaster:
    """The immutable source of every member's columns: a bathymetry
    (:class:`woof.hex.mpas_ocean.global_init_v842.Bathymetry`) and the init options (vertical grid,
    minimum depth, partial bottom cells); with ``reference`` (:class:`ReferenceDepths`, M1c) a member
    cell's observed depth is its exact-overlap mean of the reference instead of the raster's cell mean."""

    bathymetry: Any
    options: Any = None
    reference: ReferenceDepths | None = None

    def summary(self) -> dict:
        """What the members' geometry came from, for the move receipts."""
        from . import global_init_v842 as gi
        o = self.options or gi.InitOptions()
        out = {"bathymetry": getattr(self.bathymetry, "source", None), "vertical_grid": o.vertical_grid,
               "alter_ics_for_pbcs": bool(o.alter_ics_for_pbcs), "min_pbc_fraction": float(o.min_pbc_fraction),
               "cell_depths": "exact overlap of the reference" if self.reference is not None else "raster cell means"}
        if self.reference is not None:
            out["reference_cells"] = int(self.reference.depth.shape[0])
            h = hashlib.sha256(b"woof-hex.ocean-reference-depths.v1\0")
            h.update(self.reference.cells.fingerprint().encode())
            h.update(np.ascontiguousarray(self.reference.depth, np.float64).tobytes())
            out["reference_sha256"] = h.hexdigest()
        return out


#: the moving region's partial-bottom-cell threshold (M1c, user decision 2026-12-18): v8.4.2's 0.1 moves a
#: thin bottom cell's floor by up to a tenth of its layer, which no two tilings do alike, so members would
#: rest at volumes centimetres apart however their depths are averaged; with 0 and exact-overlap depths
#: the members rest at the reference's volume and a move has no offset to reconcile.  Moving members only:
#: every other init keeps v8.4.2's 0.1.
MOVING_MIN_PBC_FRACTION = 0.0


def moving_master(bathymetry, options=None, *, reference: ReferenceDepths) -> GeometryMaster:
    """The geometry master of a moving region: exact-overlap depths from ``reference`` and
    :data:`MOVING_MIN_PBC_FRACTION` (``options`` otherwise kept)."""
    import dataclasses

    from . import global_init_v842 as gi
    opts = dataclasses.replace(options or gi.InitOptions(), min_pbc_fraction=MOVING_MIN_PBC_FRACTION)
    return GeometryMaster(bathymetry=bathymetry, options=opts, reference=reference)


def member_columns(master: GeometryMaster, geom, *, bottom_depth_observed=None, cells=None) -> Columns:
    """A member's columns from the master (``geom``: :class:`~woof.hex.mpas_ocean.global_init_v842.CellGeometry`
    of the member's ocean cells, areas in m^2). ``bottom_depth_observed`` replaces the cell means
    (e.g. :mod:`woof.hex.mpas_ocean.geography`'s passage depths and smoothing, themselves deterministic).
    A master with a ``reference`` needs the member's ``cells`` (polygons) for :func:`overlap_depths`."""
    from . import global_init_v842 as gi

    options = master.options or gi.InitOptions()
    ref = gi.reference_levels(options.vertical_grid, options.n_levels, options.max_depth)
    if bottom_depth_observed is None and master.reference is not None:
        if cells is None:
            raise MoveRefusal("the master's reference depths need the member's cell polygons (cells=)")
        bottom_depth_observed = overlap_depths(master.reference, cells)
    if bottom_depth_observed is None:
        obs, _ = gi.bathymetry_cell_means(geom, master.bathymetry, block=options.bathymetry_block)
    else:
        obs = np.asarray(bottom_depth_observed, np.float64).reshape(-1)
    bd, mlc = gi.model_topography(obs, ref, minimum_depth=options.minimum_depth)
    if options.smooth_topography:
        bd, mlc = gi.smooth_topography(bd, mlc, ref, geom.cells_on_cell, geom.n_edges_on_cell)
    cols = gi.vertical_columns(bd, mlc, ref, options=options)
    return Columns(area=np.asarray(geom.area, np.float64).copy(), bottom_depth=cols["bottomDepth"],
                   max_level=np.asarray(cols["maxLevelCell"], np.int32), resting=cols["restingThickness"])


# ---------------------------------------------------------------------------
# the state
# ---------------------------------------------------------------------------


@dataclass
class OceanState:
    """What a move carries (host, 0-based cells): ``layer_thickness`` ``(n, nl)``, ``tracers``
    ``(n, nl, nt)`` (temperature first, then salinity, then any others, as named), ``velocity``
    ``(n, nl, 3)`` Cartesian cell vectors (m/s), ``ssh`` ``(n,)``."""

    layer_thickness: np.ndarray
    tracers: np.ndarray
    velocity: np.ndarray
    ssh: np.ndarray
    tracer_names: tuple[str, ...] = ("temperature", "salinity")


def _wet(columns: Columns) -> np.ndarray:
    return np.arange(columns.levels)[None, :] < columns.max_level[:, None]


def conservation(columns: Columns, state: OceanState) -> dict[str, Any]:
    """The integrals a move must keep, each a correctly rounded sum (:func:`_fsum`)."""
    wet = _wet(columns)
    vol = np.where(wet, state.layer_thickness * columns.area[:, None], 0.0)
    out: dict[str, Any] = {"volume_m3": _fsum(vol)}
    names = state.tracer_names
    for q, name in enumerate(names):
        content = _fsum(vol * state.tracers[:, :, q])
        out[f"{name}_content"] = content
        values = state.tracers[:, :, q][wet]
        out[f"{name}_range"] = [float(values.min()), float(values.max())] if values.size else [0.0, 0.0]
    if "temperature" in names:
        out["heat_J"] = RHO0 * CP_SEA_WATER * out["temperature_content"]
    for c, axis in enumerate("xyz"):
        out[f"momentum_{axis}"] = _fsum(vol * state.velocity[:, :, c])
    return out


# ---------------------------------------------------------------------------
# the map
# ---------------------------------------------------------------------------


@dataclass
class OceanMap:
    """The overlap (m^2) between the two members' OCEAN cells, rows = target, sorted columns, every
    donor column summing to its donor area (coastline change reassigned)."""

    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    n_target: int
    n_source: int
    receipt: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        h = hashlib.sha256(b"woof-hex.ocean-map.v1\0")
        for a in (self.indptr, self.indices, self.weights):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def ocean_map(overlap, source_area, *, source_cells=None, target_cells=None, target_centres=None,
              source_centres=None) -> OceanMap:
    """Restrict a full-mesh overlap (``scipy.sparse`` target x source, m^2, e.g.
    ``ConservativeMap.build(...).overlap``) to ocean cells (``source_cells``/``target_cells``: the
    ocean cells' indices in the full meshes; None: all), then make each donor column sum to its donor's
    area (``source_area``, the ocean cells'): its overlap with target land goes to its other ocean
    targets in proportion, and a donor wholly under target land goes to the nearest target ocean centre
    (``*_centres``: unit vectors, needed only then)."""
    from scipy.sparse import csc_matrix, csr_matrix

    m = csr_matrix(overlap, dtype=np.float64)
    if target_cells is not None:
        m = m[np.asarray(target_cells, np.int64)]
    if source_cells is not None:
        m = m[:, np.asarray(source_cells, np.int64)]
    m = csc_matrix(m)
    m.eliminate_zeros()
    area = np.asarray(source_area, np.float64)
    if area.shape[0] != m.shape[1]:
        raise MoveRefusal(f"{area.shape[0]} donor areas for {m.shape[1]} donor columns")
    covered = np.asarray(m.sum(axis=0)).ravel()
    orphan = np.flatnonzero(covered <= 0)
    moved = float(np.sum(np.maximum(area - covered, 0.0)[covered > 0]))
    scale = np.where(covered > 0, area / np.where(covered > 0, covered, 1.0), 0.0)
    m = csc_matrix(m.multiply(scale[None, :]))
    if orphan.size:
        if target_centres is None or source_centres is None:
            raise MoveRefusal(f"{orphan.size} donor cell(s) lie wholly under the target's land; give the centres")
        from scipy.spatial import cKDTree
        tc = np.asarray(target_centres, np.float64)
        sc = np.asarray(source_centres, np.float64)
        if target_cells is not None:
            tc = tc[np.asarray(target_cells)]
        if source_cells is not None:
            sc = sc[np.asarray(source_cells)]
        _, nearest = cKDTree(tc).query(sc[orphan], k=1)
        extra = csc_matrix((area[orphan], (nearest, orphan)), shape=m.shape)
        m = csc_matrix(m + extra)
    r = csr_matrix(m)
    r.sort_indices()
    receipt = {"coastline_area_reassigned_m2": moved, "orphan_donors": int(orphan.size),
               "orphan_area_m2": float(area[orphan].sum()) if orphan.size else 0.0,
               "donor_closure_relative_max": float(np.max(np.abs(np.asarray(r.sum(axis=0)).ravel()[area > 0]
                                                                  / area[area > 0] - 1.0)))
               if np.any(area > 0) else 0.0}
    return OceanMap(indptr=r.indptr.astype(np.int64), indices=r.indices.astype(np.int64),
                    weights=r.data.astype(np.float64), n_target=r.shape[0], n_source=r.shape[1], receipt=receipt)


# ---------------------------------------------------------------------------
# the device remap
# ---------------------------------------------------------------------------


def module_source() -> str:
    return files("woof.hex.mpas_ocean").joinpath("moving.cu").read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None, "ocn_moving.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, tuple(launch_options())).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def _fsum(a) -> float:
    """A correctly rounded sum: the same words on every host and backend, whatever numpy's SIMD does."""
    return math.fsum(np.ravel(np.asarray(a, np.float64)).tolist())


def identical_columns(source: Columns, target: Columns, mapping: OceanMap, *, tolerance: float = 1e-9) -> np.ndarray:
    """Per target cell, the donor it copies (or -1): a target row with one donor that overlaps nothing
    else, covers the target to ``tolerance`` and has the same column (area, depth, levels, resting
    thicknesses, bit for bit). Far-field cells, whose generators are frozen, are these."""
    n_in_row = np.diff(mapping.indptr)
    single = np.flatnonzero(n_in_row == 1)
    donor = mapping.indices[mapping.indptr[single]]
    donor_rows = np.bincount(mapping.indices, minlength=mapping.n_source)
    w = mapping.weights[mapping.indptr[single]]
    ok = (donor_rows[donor] == 1) & (np.abs(w / target.area[single] - 1.0) <= tolerance)
    ok &= source.area[donor] == target.area[single]
    ok &= source.max_level[donor] == target.max_level[single]
    ok &= source.bottom_depth[donor] == target.bottom_depth[single]
    ok &= np.all(source.resting[donor] == target.resting[single], axis=1)
    out = np.full(mapping.n_target, -1, np.int64)
    out[single[ok]] = donor[ok]
    return out


def remap_state(source: Columns, state: OceanState, target: Columns, mapping: OceanMap, *,
                ssh_band_threshold_m: float | None = DEFAULT_SSH_BAND_THRESHOLD_M,
                reconcile: str = "band") -> tuple[OceanState, dict]:
    """The state on ``target``'s columns (see the module docstring). Returns it and the receipt.

    ``reconcile`` (M1b): where the volume the band's new geometry holds differently goes: ``'band'`` (M1a)
    one ssh offset over the band, the copies bit for bit; ``'ocean'`` one offset over the whole ocean
    (``delta`` = the band's surplus over the ocean's area), the copies' layers stretched by it as z* does
    (``h + restingThickness delta / H``), so no ssh step forms at the band's edge.  The receipt has both
    the band's offset (``ssh_band_offset_m``) and the global mean's shift (``ssh_global_shift_m``) whichever
    is applied (``ssh_applied_offset_m``, the one ``ssh_band_threshold_m`` bounds).

    Cells whose column is the same in both members and covered by one donor alone are copied bit for
    bit; the rest (the band) are remapped level by level, given one ssh offset so the total volume is
    exact, then the monotone content fixer makes each tracer's content exact."""
    import cupy as cp

    if mapping.n_source != source.n or mapping.n_target != target.n:
        raise MoveRefusal(f"map {mapping.n_target}x{mapping.n_source} does not join {target.n} <- {source.n} cells")
    if source.levels != target.levels:
        raise MoveRefusal("the members' vertical grids differ (a common refBottomDepth is required)")
    nl, nt = source.levels, state.tracers.shape[2]
    nq = nt + 3
    nT = target.n
    copy_of = identical_columns(source, target, mapping)
    band = copy_of < 0
    f = np.ascontiguousarray(np.concatenate([state.tracers, state.velocity], axis=2), np.float64)
    h_src = np.ascontiguousarray(state.layer_thickness, np.float64)
    d = {k: cp.asarray(v) for k, v in (
        ("indptr", mapping.indptr), ("indices", mapping.indices), ("w", mapping.weights), ("h", h_src), ("f", f),
        ("mlc_s", source.max_level.astype(np.int32)), ("rest", np.ascontiguousarray(target.resting, np.float64)),
        ("mlc_t", target.max_level.astype(np.int32)))}
    vol = cp.zeros((nT, nl), np.float64)
    con = cp.zeros((nT, nl, nq), np.float64)
    _launch("ocn_move_stack", nT * nl, (d["indptr"], d["indices"], d["w"], d["h"], d["f"], d["mlc_s"], vol, con,
                                         np.int32(nT), np.int32(nl), np.int32(nq)))
    # the reference ssh (area-weighted donors) and the band's one offset, on the host in fixed order
    s_ref = np.zeros(nT)
    for t in np.flatnonzero(band):
        p0, p1 = mapping.indptr[t], mapping.indptr[t + 1]
        ww = mapping.weights[p0:p1]
        total = _fsum(ww)
        # a row without donors stays 0 here; the level kernel refuses it (status 3)
        s_ref[t] = _fsum(ww * state.ssh[mapping.indices[p0:p1]]) / total if total > 0 else 0.0
    vol_h = cp.asnumpy(vol)
    area_band = target.area[band]
    held = _fsum(vol_h[band])
    resting = _fsum(area_band * (np.sum(np.where(_wet(target), target.resting, 0.0), axis=1)[band] + s_ref[band]))
    a_band = _fsum(area_band)
    if reconcile not in ("band", "ocean"):
        raise MoveRefusal(f"reconcile={reconcile!r}: 'band' or 'ocean'")
    a_all = _fsum(target.area)
    band_offset = (held - resting) / a_band if a_band > 0 else 0.0
    global_shift = (held - resting) / a_all if a_all > 0 else 0.0
    delta = band_offset if reconcile == "band" else global_shift
    h_out = cp.zeros((nT, nl), np.float64)
    f_out = cp.zeros((nT, nl, nq), np.float64)
    ssh = cp.zeros(nT, np.float64)
    new_levels = cp.zeros(nT, np.int32)
    status = cp.zeros(nT, np.int32)
    _launch("ocn_move_level", nT, (vol, con, d["rest"], d["mlc_t"], cp.asarray(s_ref), np.float64(delta), h_out,
                                   f_out, ssh, new_levels, status, np.int32(nT), np.int32(nl), np.int32(nq)))
    status = cp.asnumpy(status)
    bad = np.flatnonzero(status * band)
    if bad.size:
        raise MoveRefusal(f"{bad.size} target column(s) without donors or with a collapsed column, first "
                          f"{bad[:5].tolist()} (status {status[bad[:5]].tolist()})")
    # copies, bit for bit
    cp_t = np.flatnonzero(~band)
    cp_s = copy_of[cp_t]
    if cp_t.size:
        ct, cs = cp.asarray(cp_t), cp.asarray(cp_s)
        h_out[ct] = d["h"][cs]
        f_out[ct] = d["f"][cs]
        ssh[ct] = cp.asarray(state.ssh)[cs]
        if reconcile == "ocean" and delta != 0.0:
            rest_c = d["rest"][ct]
            wet_c = cp.arange(nl)[None, :] < d["mlc_t"][ct][:, None]
            big_h = cp.sum(cp.where(wet_c, rest_c, 0.0), axis=1)
            h_out[ct] = cp.where(wet_c, h_out[ct] + rest_c * (delta / cp.where(big_h > 0, big_h, 1.0))[:, None],
                                 0.0)
            ssh[ct] = ssh[ct] + delta
    # the monotone content fixer, tracers only (M1b): each cell's bound is its own donors' max (content
    # missing) or min (in excess) at the level, so a fixed value stays within the range of the water it came
    # from; when that cannot restore a tracer's content (lambda outside [0, 1]), the band's donor range (M1a)
    before = conservation(source, state)
    h_np, f_np = cp.asnumpy(h_out), cp.asnumpy(f_out)
    lo = cp.zeros((nT, nl, nt), np.float64)
    hi = cp.zeros((nT, nl, nt), np.float64)
    _launch("ocn_move_range", nT, (d["indptr"], d["indices"], d["w"], d["f"], d["mlc_s"], d["mlc_t"], lo, hi,
                                   np.int32(nT), np.int32(nl), np.int32(nq), np.int32(nt)))
    lo_h, hi_h = cp.asnumpy(lo), cp.asnumpy(hi)
    wet_t = _wet(target)
    vstar = np.where(wet_t, h_np * target.area[:, None], 0.0)
    lam = np.zeros(nt)
    bound = np.zeros(nt)
    cells = np.zeros((nT, nl, nt), np.float64)
    kind = {}
    band_wet = wet_t & band[:, None]
    for q, name in enumerate(state.tracer_names):
        miss = before[f"{name}_content"] - _fsum(vstar * f_np[:, :, q])
        # a miss at the sums' own rounding (a uniform tracer, identical columns) is left alone
        floor = 16.0 * np.finfo(np.float64).eps * abs(before[f"{name}_content"])
        if not abs(miss) > floor:
            kind[name] = "none"
            continue
        cells[:, :, q] = hi_h[:, :, q] if miss > 0 else lo_h[:, :, q]
        room = _fsum(np.where(band_wet, vstar * (cells[:, :, q] - f_np[:, :, q]), 0.0))
        if room != 0.0 and 0.0 <= miss / room <= 1.0:
            lam[q] = miss / room
            kind[name] = "cell"
            continue
        lo_b, hi_b = before[f"{name}_range"]
        bound[q] = hi_b if miss > 0 else lo_b
        room = _fsum(np.where(band_wet, vstar * (bound[q] - f_np[:, :, q]), 0.0))
        if hi_b > lo_b and room != 0.0:
            lam[q] = miss / room
            kind[name] = "band"
        else:
            raise MoveRefusal(f"{name}: content off by {miss:.6e} and the fixer has no room to restore it "
                              f"(range [{lo_b}, {hi_b}])")
    if np.any(lam > 1.0) or np.any(lam < 0.0):
        raise MoveRefusal(f"the content fixer needs lambda {lam.tolist()} outside [0, 1] (a tracer's content cannot "
                          "be restored within the donors' range)")
    by_cell = np.array([kind.get(n) == "cell" for n in state.tracer_names])
    band_u8 = cp.asarray(band.astype(np.uint8))
    if np.any(lam * by_cell):
        _launch("ocn_move_fix_cells", nT * nl, (f_out, d["mlc_t"], band_u8, cp.asarray(np.where(by_cell, lam, 0.0)),
                                                cp.asarray(cells), np.int32(nT), np.int32(nl), np.int32(nq),
                                                np.int32(nt)))
    if np.any(lam * ~by_cell):
        _launch("ocn_move_fix", nT * nl, (f_out, d["mlc_t"], band_u8, cp.asarray(np.where(by_cell, 0.0, lam)),
                                          cp.asarray(bound), np.int32(nT), np.int32(nl), np.int32(nq), np.int32(nt)))
    if np.any(lam):
        f_np = cp.asnumpy(f_out)
    out = OceanState(layer_thickness=h_np, tracers=np.ascontiguousarray(f_np[:, :, :nt]),
                     velocity=np.ascontiguousarray(f_np[:, :, nt:]), ssh=cp.asnumpy(ssh),
                     tracer_names=state.tracer_names)
    after = conservation(target, out)
    rel = {k: (after[k] - before[k]) / abs(before[k]) if before[k] else after[k] - before[k]
           for k in before if not k.endswith("_range")}
    s_src = np.zeros(nT)
    s_src[cp_t] = state.ssh[cp_s]
    change = out.ssh - np.where(band, s_ref, s_src)
    receipt = {
        "schema": "woof-hex.ocean-move.v1",
        "source_columns_sha256": source.fingerprint(), "target_columns_sha256": target.fingerprint(),
        "map_sha256": mapping.fingerprint(), "map": dict(mapping.receipt),
        "copied_cells": int(cp_t.size), "band_cells": int(band.sum()),
        "before": before, "after": after, "relative_change": rel,
        "new_wet_levels": int(cp.asnumpy(new_levels)[band].sum()),
        "ssh_band_offset_m": float(band_offset), "ssh_global_shift_m": float(global_shift),
        "ssh_applied_offset_m": float(delta), "ssh_reconciliation": reconcile,
        "ssh_rms_change_m": math.sqrt(_fsum(target.area * change * change) / a_all) if a_all > 0 else 0.0,
        "ssh_rms_change_about_mean_m": (
            math.sqrt(_fsum(target.area * (change - _fsum(target.area * change) / a_all) ** 2) / a_all)
            if a_all > 0 else 0.0),
        "content_fixer_lambda": dict(zip(state.tracer_names, lam.tolist())),
        "content_fixer_bound": {n: kind.get(n, "none") for n in state.tracer_names},
    }
    if ssh_band_threshold_m is not None and abs(delta) > ssh_band_threshold_m:
        raise MoveRefusal(f"the {reconcile}'s ssh offset {delta:.3e} m exceeds {ssh_band_threshold_m} m: the "
                          "members' bathymetry holds different volumes (refused; see the receipt)", receipt)
    return out, receipt


def ssh_drift_check(receipts, *, warn_m: float | None = DEFAULT_SSH_DRIFT_WARN_M) -> float:
    """The global mean ssh's total shift over the moves of ``receipts`` (m; each move's
    ``ssh_global_shift_m``), with a warning beyond ``warn_m`` (None: never).

    The total is not a random walk: volume is conserved, so after any path of moves it is
    ``(V - V_rest(member)) / A``, the volume the current member's geometry rests at relative to the first's;
    it is bounded by how much the members' bathymetry disagrees, never by the number of moves."""
    import warnings

    total = math.fsum(float(r.get("ssh_global_shift_m", 0.0)) for r in receipts)
    if warn_m is not None and abs(total) > warn_m:
        warnings.warn(f"the moves have shifted the global mean ssh by {total:.3e} m (beyond {warn_m} m): the "
                      "members' bathymetry rests at different volumes", RuntimeWarning, stacklevel=2)
    return total


# ---------------------------------------------------------------------------
# velocity: edges <-> cell vectors, and the barotropic divergence correction
# ---------------------------------------------------------------------------


def _xyz(lat, lon) -> np.ndarray:
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def edge_normals(mesh: Mapping, *, one_based: bool = True) -> np.ndarray:
    """Unit edge normals (from the first cell of ``cellsOnEdge`` to the second, tangent at the edge's
    midpoint), on the unit sphere; zero for a boundary edge."""
    coe = np.asarray(mesh["cellsOnEdge"], np.int64) - (1 if one_based else 0)
    c = _xyz(mesh["latCell"], mesh["lonCell"])
    n = c.shape[0]
    ok = np.all((coe >= 0) & (coe < n), axis=1)
    a, b = c[np.where(ok, coe[:, 0], 0)], c[np.where(ok, coe[:, 1], 0)]
    mid = a + b
    mid /= np.maximum(np.linalg.norm(mid, axis=1), 1e-300)[:, None]
    d = b - a
    d -= np.sum(d * mid, axis=1)[:, None] * mid
    norm = np.linalg.norm(d, axis=1)
    return np.where(ok[:, None], d / np.where(norm > 0, norm, 1.0)[:, None], 0.0)


def cell_vectors(mesh: Mapping, normal_velocity: np.ndarray, max_level: np.ndarray, *,
                 one_based: bool = True) -> np.ndarray:
    """Per cell and level, the tangent vector whose components along the cell's edge normals best fit
    the edges' ``normalVelocity`` (least squares; zero below ``max_level``). ``(n, nl, 3)``."""
    eoc = np.asarray(mesh["edgesOnCell"], np.int64) - (1 if one_based else 0)
    ne = np.asarray(mesh["nEdgesOnCell"], np.int64)
    nrm = edge_normals(mesh, one_based=one_based)
    n_edges = nrm.shape[0]
    centre = _xyz(mesh["latCell"], mesh["lonCell"])
    east = np.stack((-np.sin(np.asarray(mesh["lonCell"], np.float64)),
                     np.cos(np.asarray(mesh["lonCell"], np.float64)), np.zeros(centre.shape[0])), axis=-1)
    north = np.cross(centre, east)
    valid = (np.arange(eoc.shape[1])[None, :] < ne[:, None]) & (eoc >= 0) & (eoc < n_edges)
    e = np.where(valid, eoc, 0)
    ue = np.einsum("cjk,ck->cj", nrm[e], east) * valid
    un = np.einsum("cjk,ck->cj", nrm[e], north) * valid
    g = np.stack((np.stack((np.sum(ue * ue, 1), np.sum(ue * un, 1)), -1),
                  np.stack((np.sum(un * ue, 1), np.sum(un * un, 1)), -1)), -2)          # (n, 2, 2)
    u = np.asarray(normal_velocity, np.float64)[e]                                    # (n, j, nl)
    u = np.where(valid[:, :, None], u, 0.0)
    rhs = np.stack((np.einsum("cj,cjl->cl", ue, u), np.einsum("cj,cjl->cl", un, u)), -1)  # (n, nl, 2)
    sol = np.linalg.solve(g[:, None, :, :], rhs[..., None])[..., 0]                  # (n, nl, 2)
    vec = sol[..., 0:1] * east[:, None, :] + sol[..., 1:2] * north[:, None, :]
    wet = np.arange(vec.shape[1])[None, :] < np.asarray(max_level)[:, None]
    return np.where(wet[..., None], vec, 0.0)


def edge_velocity(mesh: Mapping, vectors: np.ndarray, max_level: np.ndarray, *, one_based: bool = True) -> np.ndarray:
    """``normalVelocity`` ``(n_edges, nl)``: the mean of the two cells' vectors along the edge normal
    where both are wet at the level, zero elsewhere."""
    coe = np.asarray(mesh["cellsOnEdge"], np.int64) - (1 if one_based else 0)
    n = vectors.shape[0]
    ok = np.all((coe >= 0) & (coe < n), axis=1)
    a, b = np.where(ok, coe[:, 0], 0), np.where(ok, coe[:, 1], 0)
    nrm = edge_normals(mesh, one_based=one_based)
    mean = 0.5 * (vectors[a] + vectors[b])
    u = np.einsum("elk,ek->el", mean, nrm)
    nl = vectors.shape[1]
    mlc = np.asarray(max_level)
    wet = ok[:, None] & (np.arange(nl)[None, :] < np.minimum(mlc[a], mlc[b])[:, None])
    return np.where(wet, u, 0.0)


def _edge_terms(mesh, layer_thickness, max_level, one_based, radius):
    coe = np.asarray(mesh["cellsOnEdge"], np.int64) - (1 if one_based else 0)
    n = np.asarray(layer_thickness).shape[0]
    ok = np.all((coe >= 0) & (coe < n), axis=1)
    a, b = np.where(ok, coe[:, 0], 0), np.where(ok, coe[:, 1], 0)
    nl = np.asarray(layer_thickness).shape[1]
    mlc = np.asarray(max_level)
    wet = ok[:, None] & (np.arange(nl)[None, :] < np.minimum(mlc[a], mlc[b])[:, None])
    h_edge = np.where(wet, 0.5 * (layer_thickness[a] + layer_thickness[b]), 0.0)
    dv = np.asarray(mesh["dvEdge"], np.float64) * radius
    dc = np.asarray(mesh["dcEdge"], np.float64) * radius
    return a, b, ok, wet, h_edge, dv, dc


def transport_divergence(mesh: Mapping, normal_velocity, layer_thickness, max_level, area, *,
                         one_based: bool = True, radius: float = 1.0) -> np.ndarray:
    """Per cell, the barotropic transport divergence ``sum_e s dvEdge sum_k h_e u_e / A`` (m/s), the
    edge normal pointing from ``cellsOnEdge[0]`` to ``[1]``."""
    a, b, ok, wet, h_edge, dv, _ = _edge_terms(mesh, layer_thickness, max_level, one_based, radius)
    flux = np.sum(h_edge * np.where(wet, normal_velocity, 0.0), axis=1) * dv * ok
    n = np.asarray(area).shape[0]
    div = np.zeros(n)
    np.add.at(div, a, flux)
    np.add.at(div, b, -flux)
    return div / np.asarray(area, np.float64)


def divergence_correction(mesh: Mapping, normal_velocity, layer_thickness, max_level, area, target_div, *,
                          one_based: bool = True, radius: float = 1.0, active=None,
                          fixed=None) -> tuple[np.ndarray, dict]:
    """``normal_velocity`` plus a barotropic potential's gradient (the same on every wet level of an
    edge) so its transport divergence equals ``target_div`` per cell (m/s; the mean over each connected
    ocean is removed, as a closed basin's must be zero). One sparse SPD solve per call.

    ``active`` (bool per cell, M1b): the potential lives on these cells alone and is zero on the rest, so
    an edge between two inactive cells (a copied far field's) keeps its velocity bit for bit and only the
    active cells' divergences are set; an active region that touches no inactive cell is a closed basin
    (its mean removed, one cell pinned). ``fixed`` (bool per edge): edges held bit for bit whatever their
    cells (copied edges between active cells at the band's edge); the potential does not act across them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve

    a, b, ok, wet, h_edge, dv, dc = _edge_terms(mesh, layer_thickness, max_level, one_based, radius)
    area = np.asarray(area, np.float64)
    n = area.shape[0]
    big_h = np.sum(h_edge, axis=1)
    use = ok & (big_h > 0)
    if fixed is not None:
        use &= ~np.asarray(fixed, bool)
    k = np.where(use, big_h * dv / np.where(dc > 0, dc, 1.0), 0.0)            # flux per unit potential jump
    now = transport_divergence(mesh, normal_velocity, layer_thickness, max_level, area,
                               one_based=one_based, radius=radius)
    # residual volume flux per cell (m3/s) to supply
    r = (np.asarray(target_div, np.float64) - now) * area
    ea, eb, ek = a[use], b[use], k[use]
    lap = coo_matrix((np.concatenate([ek, ek, -ek, -ek]),
                      (np.concatenate([ea, eb, ea, eb]), np.concatenate([ea, eb, eb, ea]))), shape=(n, n)).tocsr()
    act = np.ones(n, bool) if active is None else np.asarray(active, bool)
    cells = np.flatnonzero(act)
    inner = lap[cells][:, cells]
    n_comp, sub_labels = connected_components(inner, directed=False)
    # a component with an edge to an inactive cell is grounded there (phi = 0): no mean to remove
    grounded = np.zeros(n_comp, bool)
    out_edges = use & (act[a] != act[b])
    if np.any(out_edges):
        where = np.full(n, -1, np.int64)
        where[cells] = sub_labels
        ends = np.where(act[a[out_edges]], a[out_edges], b[out_edges])
        grounded[np.unique(where[ends])] = True
    rc = r[cells]
    counts = np.bincount(sub_labels, minlength=n_comp)
    mean = np.bincount(sub_labels, weights=rc, minlength=n_comp) / np.maximum(counts, 1)
    rc = rc - np.where(grounded, 0.0, mean)[sub_labels]
    r[cells] = rc
    # pin the lowest cell of each closed component
    first = np.unique(sub_labels, return_index=True)[1]
    pins = first[~grounded[sub_labels[first]]]
    keep = np.setdiff1d(np.arange(cells.size), pins)
    phi = np.zeros(n)
    if keep.size:
        sub = inner[keep][:, keep].tocsc()
        # flux from a to b per edge is k (phi_a - phi_b); divergence at a gains +k(phi_a - phi_b)
        phi[cells[keep]] = spsolve(sub, rc[keep])
    labels = np.full(n, n_comp, np.int64)
    labels[cells] = sub_labels
    du = np.where(use, (phi[a] - phi[b]) / np.where(big_h > 0, big_h, 1.0) * (k / np.where(dv > 0, dv, 1.0)), 0.0)
    nv_in = np.asarray(normal_velocity, np.float64)
    corrected = np.where(wet, np.where(use[:, None], nv_in + du[:, None], nv_in), 0.0)
    after = transport_divergence(mesh, corrected, layer_thickness, max_level, area, one_based=one_based, radius=radius)
    resid = np.asarray(target_div, np.float64) - after
    comp_area = np.bincount(labels, weights=area, minlength=n_comp + 1)
    shift = np.bincount(labels, weights=resid * area, minlength=n_comp + 1) / np.where(comp_area > 0, comp_area, 1.0)
    shift[n_comp] = 0.0
    shift[:n_comp][grounded] = 0.0
    resid = np.where(act, resid - shift[labels], 0.0)
    return corrected, {"components": int(n_comp), "grounded_components": int(grounded.sum()),
                       "max_correction_m_s": float(np.max(np.abs(du))) if du.size else 0.0,
                       "residual_divergence_max": float(np.max(np.abs(resid))) if resid.size else 0.0}


# ---------------------------------------------------------------------------
# the model's pools (M1b): a running member's state onto the next member's init pools
# ---------------------------------------------------------------------------

#: the packages whose own state a move does not carry: a run with one of them on is refused
UNCARRIED_PACKAGES = ("config_use_freq_filtered_thickness", "config_use_frazil_ice_formation",
                      "config_land_ice_flux_mode")


def _host_array(value) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    import cupy as cp
    return cp.asnumpy(value)


def pool_mesh(pools: Mapping) -> dict:
    """The mesh arrays :func:`cell_vectors`, :func:`edge_velocity` and :func:`transport_divergence` read
    (host, cells ``[:nCells]``, edges ``[:nEdges]``, 1-based connectivity in the pools' own order)."""
    m = pools["mesh"]
    n, ne = int(m["nCells"]), int(m["nEdges"])
    out = {k: _host_array(m[k])[:n] for k in ("latCell", "lonCell", "edgesOnCell", "nEdgesOnCell", "areaCell")}
    out.update({k: _host_array(m[k])[:ne] for k in ("cellsOnEdge", "dvEdge", "dcEdge")})
    return out


def pool_columns(pools: Mapping) -> Columns:
    """A member's :class:`Columns` from its pools (an init file's host pools or a running member's)."""
    m = pools["mesh"]
    n = int(m["nCells"])
    return Columns(area=np.asarray(_host_array(m["areaCell"])[:n], np.float64).copy(),
                   bottom_depth=np.asarray(_host_array(m["bottomDepth"])[:n], np.float64).copy(),
                   max_level=np.asarray(_host_array(m["maxLevelCell"])[:n], np.int32).copy(),
                   resting=np.asarray(_host_array(pools["verticalMesh"]["restingThickness"])[:n], np.float64).copy())


def _tracer_groups(pools: Mapping) -> list[str]:
    from .stream_io_v842 import TRACER_GROUPS
    return [g for g in TRACER_GROUPS if pools["tracers"].get(g) is not None]


def _tracer_names(pools: Mapping) -> tuple[str, ...]:
    tr = pools["tracers"]
    names = []
    for group in _tracer_groups(pools):
        nt = int(np.shape(tr[group])[2])
        if group == "activeTracers":
            label = {int(tr["index_temperature"]) - 1: "temperature", int(tr["index_salinity"]) - 1: "salinity"}
            names += [label.get(q, f"activeTracers{q + 1}") for q in range(nt)]
        else:
            names += [f"{group}{q + 1}" for q in range(nt)]
    return tuple(names)


def check_carried(configs: Mapping) -> None:
    """Refuse a configuration whose packages hold state a move would drop (:data:`UNCARRIED_PACKAGES`)."""
    for key in UNCARRIED_PACKAGES:
        value = configs.get(key)
        if value not in (None, False, "off"):
            raise MoveRefusal(f"{key} = {value!r}: its state is not carried across a move (set it off for a "
                              "moving ocean region)")


def pool_state(pools: Mapping) -> tuple[OceanState, np.ndarray]:
    """A running member's current state (time level 1) as an :class:`OceanState`, the velocity as cell
    vectors (:func:`cell_vectors`), and its ``normalVelocity`` ``(nEdges, nl)`` (host)."""
    m, st, tr = pools["mesh"], pools["state"], pools["tracers"]
    n, ne = int(m["nCells"]), int(m["nEdges"])
    h = np.asarray(_host_array(st["layerThickness"])[:n], np.float64)
    nv = np.asarray(_host_array(st["normalVelocity"])[:ne], np.float64)
    tracers = np.concatenate([np.asarray(_host_array(tr[g])[:n], np.float64) for g in _tracer_groups(pools)], axis=2)
    mlc = np.asarray(_host_array(m["maxLevelCell"])[:n], np.int32)
    ssh = np.asarray(_host_array(st["ssh"])[:n], np.float64)
    vectors = cell_vectors(pool_mesh(pools), nv, mlc)
    return OceanState(layer_thickness=np.ascontiguousarray(h), tracers=np.ascontiguousarray(tracers),
                      velocity=vectors, ssh=ssh.copy(), tracer_names=_tracer_names(pools)), nv


def _copied_edges(source_mesh: Mapping, target_mesh: Mapping, copy_of: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                                                                                np.ndarray]:
    """Target edges whose two cells are both copies of two cells that share a source edge: the target edges,
    their source edges and the orientation sign (+1: the same first cell)."""
    s_coe = np.asarray(source_mesh["cellsOnEdge"], np.int64) - 1
    t_coe = np.asarray(target_mesh["cellsOnEdge"], np.int64) - 1
    ns = copy_of.shape[0]
    n_src_cells = int(np.asarray(source_mesh["latCell"]).shape[0])
    ok_s = np.all((s_coe >= 0) & (s_coe < n_src_cells), axis=1)
    key = {}
    for e in np.flatnonzero(ok_s):
        a, b = int(s_coe[e, 0]), int(s_coe[e, 1])
        key[(a, b)] = (e, 1.0)
        key[(b, a)] = (e, -1.0)
    ok_t = np.all((t_coe >= 0) & (t_coe < ns), axis=1)
    rows, src, sign = [], [], []
    for e in np.flatnonzero(ok_t):
        a, b = copy_of[t_coe[e, 0]], copy_of[t_coe[e, 1]]
        if a < 0 or b < 0:
            continue
        hit = key.get((int(a), int(b)))
        if hit is not None:
            rows.append(e)
            src.append(hit[0])
            sign.append(hit[1])
    return np.asarray(rows, np.int64), np.asarray(src, np.int64), np.asarray(sign, np.float64)


def move_pools(source_pools: Mapping, target_host: dict, mapping: OceanMap, *,
               ssh_band_threshold_m: float | None = DEFAULT_SSH_BAND_THRESHOLD_M, reconcile: str = "band") -> dict:
    """Carry a running member's state (``source_pools``, device or host) onto the next member's host
    pools (``target_host``: :func:`woof.hex.mpas_ocean.stream_io_v842.read_input` of its init file, the
    state written in place) through ``mapping`` (:func:`ocean_map`, target x source ocean cells).

    The columns are remapped by :func:`remap_state`; the target's ``normalVelocity`` is its cells'
    remapped vectors along the edge normals (:func:`edge_velocity`), except edges between two copied cells
    that were one source edge, which are copied bit for bit; then :func:`divergence_correction`, its
    potential on the cells that are not copies or touch a non-copied edge, sets their barotropic transport
    divergence to the donors' (the source's divergence remapped as an intensive field), so a state at rest
    stays at rest and the far field is the source's word for word. The target then starts as from an init
    file (``woof.hex.mpas_ocean.mesh_init_v842.forward_mode_init``): the barotropic split, the diagnostics
    and the parameterisations' state are diagnosed from the carried state, not carried. Returns the
    receipt (:func:`remap_state`'s, plus the velocity's)."""
    if _tracer_names(source_pools) != _tracer_names(target_host):
        raise MoveRefusal("the members carry different tracers")
    source = pool_columns(source_pools)
    target = pool_columns(target_host)
    state, nv_src = pool_state(source_pools)
    out, receipt = remap_state(source, state, target, mapping, ssh_band_threshold_m=ssh_band_threshold_m,
                               reconcile=reconcile)
    s_mesh, t_mesh = pool_mesh(source_pools), pool_mesh(target_host)
    copy_of = identical_columns(source, target, mapping)
    nv = edge_velocity(t_mesh, out.velocity, target.max_level)
    rows, src, sign = _copied_edges(s_mesh, t_mesh, copy_of)
    if rows.size:
        nv[rows] = nv_src[src] * sign[:, None]
    # the cells whose divergence the correction sets: not copies, or on an edge that is not copied
    t_coe = np.asarray(t_mesh["cellsOnEdge"], np.int64) - 1
    n_t = target.n
    ok = np.all((t_coe >= 0) & (t_coe < n_t), axis=1)
    copied_edge = np.zeros(t_coe.shape[0], bool)
    copied_edge[rows] = True
    active = copy_of < 0
    loose = ok & ~copied_edge
    active[t_coe[loose, 0]] = True
    active[t_coe[loose, 1]] = True
    div_src = transport_divergence(s_mesh, nv_src, state.layer_thickness, source.max_level, source.area)
    from scipy.sparse import csr_matrix
    wmat = csr_matrix((mapping.weights, mapping.indices, mapping.indptr), shape=(n_t, mapping.n_source))
    total = np.asarray(wmat.sum(axis=1)).ravel()
    target_div = np.where(total > 0, (wmat @ div_src) / np.where(total > 0, total, 1.0), 0.0)
    copies = copy_of >= 0
    target_div[copies] = div_src[copy_of[copies]]
    nv, velocity = divergence_correction(t_mesh, nv, out.layer_thickness, target.max_level, target.area, target_div,
                                         active=active, fixed=copied_edge)
    m = target_host["mesh"]
    n, ne = int(m["nCells"]), int(m["nEdges"])
    st, tr = target_host["state"], target_host["tracers"]
    st["layerThickness"][:n] = out.layer_thickness
    st["normalVelocity"][:ne] = nv
    if st.get("ssh") is not None:
        st["ssh"][:n] = out.ssh
    q = 0
    for group in _tracer_groups(target_host):
        k = int(np.shape(tr[group])[2])
        tr[group][:n] = out.tracers[:, :, q:q + k]
        q += k
    receipt["velocity"] = dict(velocity, copied_edges=int(rows.size), active_cells=int(active.sum()))
    return receipt
