"""Porous immersed obstacles on the hex dycore (``--obstacle-opt 1``, opt-in).

The phase-1 method of :mod:`woof.core.obstacles` (resolved buildings on the
WRF route) moved onto the MPAS C-grid: the edge-normal momentum ``rho_u`` on
the Voronoi edges and the vertical momentum ``rho_w`` on the cells' w faces.
It is woof's own option, beyond WRF and MPAS parity, and never a default.

GEOMETRY.  A ``woof-buildings.v1`` morphology aggregated onto the mesh's own
cells (:class:`woof.static.buildings.VoronoiGrid`, shape ``(1, nCells)``).
Each layer's solid fraction comes from the building height histogram and the
cell's level heights above ground (``zgrid - zgrid[0]``); a layer is solid at
``obstacle_solid_fraction``.  An edge takes its values from the two cells
sharing it (the C-grid blocked-face rule of phase 1).

RATE.  Every face touching an obstacle gets ``k = a/dt + b |U|``:

* ``a = obstacle_relax_factor`` where either cell (edge) or either layer
  (w face) is solid: Brinkman volume penalisation;
* ``b = Cd a_n + W``.  ``a_n`` is the frontal area density for flow along
  the edge normal, ``|cos t| lambda_fx + |sin t| lambda_fy`` (``t`` the
  edge's ``angleEdge``, x/y local east/north) spread over the cell's
  building volume profile, mean of the two cells, open layers only.  ``W``
  is the log-law wall stress of the walls of the two cells:
  ``(kappa/ln(d/z0))^2 dvEdge / areaCell |sin(t - t')|`` per solid
  neighbour across edge ``t'`` (``d = dcEdge/2``; the wall parallel to the
  flow drags it, the facing wall is the penalisation's), plus
  ``(kappa/ln(dz/2z0))^2 / dz`` over a solid layer below.  w faces take the
  side walls only (vertical flow is parallel to all of them).

The RK-stage tendency takes ``k/(1 + k dt)`` times the stage's coupled
momentum, after the stage's own slow terms (edges: after the saved Euler
pool, physics and Held-Suarez; w: after the saved Euler w and before the
omega conversion), every RK stage of every dynamics subcycle, with ``dt``
that subcycle's step.  The acoustic steps carry it as held slow forcing; no
acoustic kernel changes.  ``|U|`` on an edge is ``sqrt(u^2 + v^2 + w^2)``
from the stage's normal velocity, MPAS's reconstructed tangential velocity
and the four w values around the edge; on a w face it is ``w`` and the two
layers' cell speed from MPAS's kinetic-energy form.

OFF.  ``CudaDryDycoreDriver.obstacles`` is None: the stage loop tests one
attribute, nothing is imported, allocated or launched.

The ground is not an obstacle (the surface layer or the LES surface owns it);
the idealised cases (``woof.verify.cases.hex_obstacles``) ask for the same
wall law on the lowest layer with ``ground_wall=True``.  Scalars are not
masked and buildings exchange no moisture; heat only with
``obstacle_heat_opt = 1`` (HEAT below).

HEAT.  With ``obstacle_heat_opt = 1`` the facades (a solid neighbour across
an edge, same layer; area over volume ``dvEdge / areaCell``) and roofs (a
solid layer below; ``1 / dz``) of each fluid cell exchange sensible heat at
fixed temperatures through WRF BEP+BEM's ``flux_wall`` and ``flux_flat``
(``kernels/obstacle_heat.cu``, ``obstacle_heat_mesh``), and each RK stage
subtracts ``(1 + Rv/Rd qv) sum(sf A/V) / (zz cp)`` from the coupled
``rho_zz theta_m`` tendency after its dynamics and physics.  The flux laws
keep BEP's own cp (1004, its wall-coefficient cap and roof flux); the
tendency divides by MPAS's (1004.5), so the air's heat is MPAS's.  This is
the 0.05% of the two constants, as on the WRF route, which also mixes BEP's
and WRF's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

#: Phase-1 key names and defaults (woof.config.RunConfig obstacle_*).
DEFAULTS = dict(obstacle_solid_fraction=0.5, obstacle_relax_factor=10.0,
                obstacle_drag_coefficient=0.4, obstacle_wall_z0=0.01)
#: As phase 1: above this spacing the urban canopy schemes are the tool.
MAX_SPACING_M = 500.0
_BLOCK = 128

_CUDA_SOURCE = r'''
// woof's opt-in porous immersed obstacles on the MPAS C-grid (not MPAS).
// Sparse face lists; k = a/dt + b|U|; tend -= k/(1+k dt) * momentum.
// Scalar operation order of woof/core/kernels/obstacle_drag.cu, one
// round-to-nearest intrinsic per operation, no contraction.
extern "C" __global__ void hex_obstacle_edges_f32(
    const int nlev, const int nedges, const int ncells, const int nfaces,
    const float dt, const int *face, const float *a, const float *b,
    const int *cells_on_edge, const float *u, const float *v,
    const float *w, const float *momentum, float *tend)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= nfaces) return;
    const int idx = face[n];
    const int k = idx / nedges;
    const int e = idx - k * nedges;
    const int c1 = cells_on_edge[2 * e];
    const int c2 = cells_on_edge[2 * e + 1];
    const float uu = u[idx];
    const float vv = v[idx];
    const float ww = __fmul_rn(0.25f, __fadd_rn(
        __fadd_rn(w[k * ncells + c1], w[k * ncells + c2]),
        __fadd_rn(w[(k + 1) * ncells + c1], w[(k + 1) * ncells + c2])));
    const float speed = __fsqrt_rn(__fadd_rn(__fadd_rn(__fmul_rn(uu, uu),
        __fmul_rn(vv, vv)), __fmul_rn(ww, ww)));
    const float rate = __fadd_rn(__fdiv_rn(a[n], dt), __fmul_rn(b[n], speed));
    if (!(rate > 0.0f)) return;
    const float keff = __fdiv_rn(rate, __fadd_rn(1.0f, __fmul_rn(rate, dt)));
    tend[idx] = __fsub_rn(tend[idx], __fmul_rn(keff, momentum[idx]));
}

extern "C" __global__ void hex_obstacle_wfaces_f32(
    const int nlev, const int nedges, const int ncells, const int max_edges,
    const int nfaces, const float dt, const int *face, const float *a,
    const float *b, const int *n_edges_on_cell, const int *edges_on_cell,
    const float *ke_weight, const float *u, const float *w,
    const float *momentum, float *tend)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= nfaces) return;
    const int idx = face[n];
    const int k = idx / ncells;              // 1 .. nlev-1
    const int c = idx - k * ncells;
    float below = 0.0f;
    float above = 0.0f;
    for (int s = 0; s < n_edges_on_cell[c]; ++s) {
        const int e = edges_on_cell[c * max_edges + s];
        const float weight = ke_weight[c * max_edges + s];
        const float ul = u[(k - 1) * nedges + e];
        const float uh = u[k * nedges + e];
        below = __fadd_rn(below, __fmul_rn(weight, __fmul_rn(ul, ul)));
        above = __fadd_rn(above, __fmul_rn(weight, __fmul_rn(uh, uh)));
    }
    const float ww = w[idx];
    const float horizontal = __fmul_rn(0.5f, __fadd_rn(below, above));
    const float speed = __fsqrt_rn(__fadd_rn(horizontal, __fmul_rn(ww, ww)));
    const float rate = __fadd_rn(__fdiv_rn(a[n], dt), __fmul_rn(b[n], speed));
    if (!(rate > 0.0f)) return;
    const float keff = __fdiv_rn(rate, __fadd_rn(1.0f, __fmul_rn(rate, dt)));
    tend[idx] = __fsub_rn(tend[idx], __fmul_rn(keff, momentum[idx]));
}
'''


#: The heat-exchange keys (woof.config.OBSTACLE_HEAT_RUN_DEFAULTS), carried
#: in settings, receipts and checkpoint identities only when the heat is on.
HEAT_KEYS = ("obstacle_heat_opt", "obstacle_wall_temperature", "obstacle_roof_temperature")
#: obstacle_heat_opt = 2's keys (the facet energy balance, woof.core.obstacle_facets).
FACET_KEYS = ("obstacle_indoor_temperature", "obstacle_wall_material", "obstacle_roof_material")


@dataclass(frozen=True)
class ObstacleSettings:
    """The run's obstacle switches: phase 1's keys, phase 1's defaults."""

    obstacle_file: str = ""
    obstacle_solid_fraction: float = DEFAULTS["obstacle_solid_fraction"]
    obstacle_relax_factor: float = DEFAULTS["obstacle_relax_factor"]
    obstacle_drag_coefficient: float = DEFAULTS["obstacle_drag_coefficient"]
    obstacle_wall_z0: float = DEFAULTS["obstacle_wall_z0"]
    obstacle_heat_opt: int = 0
    obstacle_wall_temperature: float = 0.0
    obstacle_roof_temperature: float = 0.0
    obstacle_indoor_temperature: float = 0.0
    obstacle_wall_material: str = ""
    obstacle_roof_material: str = ""

    def __post_init__(self):
        s = float(self.obstacle_solid_fraction)
        if not (math.isfinite(s) and 0.0 < s <= 1.0):
            raise ValueError(f"obstacle_solid_fraction {s!r} must lie in (0, 1]")
        for name in ("obstacle_relax_factor", "obstacle_drag_coefficient",
                     "obstacle_wall_z0"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} {value!r} must be finite and positive")
        # The WRF route's refusals, word for word (opt in {0, 1, 2}; both
        # temperatures in range when on; none set when off; option 2's keys
        # only with it, and exact mode refuses option 2 by name).
        from types import SimpleNamespace

        from woof.config import _validate_obstacle_heat
        from woof.correct_mode import exact_run
        _validate_obstacle_heat(SimpleNamespace(
            obstacle_opt=1, facet_exact_mode=exact_run(),
            **{key: getattr(self, key) for key in HEAT_KEYS + FACET_KEYS}))

    def as_dict(self) -> dict:
        out = dict(obstacle_opt=1, obstacle_file=str(self.obstacle_file),
                   obstacle_solid_fraction=float(self.obstacle_solid_fraction),
                   obstacle_relax_factor=float(self.obstacle_relax_factor),
                   obstacle_drag_coefficient=float(self.obstacle_drag_coefficient),
                   obstacle_wall_z0=float(self.obstacle_wall_z0))
        if self.obstacle_heat_opt:
            out.update(obstacle_heat_opt=int(self.obstacle_heat_opt),
                       obstacle_wall_temperature=float(self.obstacle_wall_temperature),
                       obstacle_roof_temperature=float(self.obstacle_roof_temperature))
        if self.obstacle_heat_opt == 2:
            out.update(obstacle_indoor_temperature=float(self.obstacle_indoor_temperature),
                       obstacle_wall_material=str(self.obstacle_wall_material),
                       obstacle_roof_material=str(self.obstacle_roof_material))
        return out


@dataclass
class HostMesh:
    """The few mesh arrays the coefficients read (host copies, 0-based)."""

    cells_on_edge: np.ndarray       # (nEdges, 2)
    edges_on_cell: np.ndarray       # (nCells, maxEdges)
    n_edges_on_cell: np.ndarray     # (nCells,)
    dc_edge: np.ndarray
    dv_edge: np.ndarray
    area_cell: np.ndarray
    angle_edge: np.ndarray
    z_w: np.ndarray                 # (nlev + 1, nCells) m above ground
    valid_cell: np.ndarray          # (nCells,) bool: may hold obstacles
    #: woof.static.buildings.mesh_identity of the resident mesh's real cells;
    #: None where the caller has no cell centres (a hand-built test mesh).
    mesh_identity: str | None = None
    #: cells of the product's own mesh: a limited-area run carries one padded
    #: (garbage) column after them, which the product leaves out.  None: nCells.
    n_product_cells: int | None = None

    @property
    def n_cells(self) -> int:
        return int(self.area_cell.size)

    @property
    def n_edges(self) -> int:
        return int(self.dc_edge.size)


def _wall(spacing, z0):
    from woof.core.obstacles import _wall_coefficient
    return _wall_coefficient(spacing, z0)


def _wall_law(d_spacing, z0):
    """``(kappa/ln((spacing/2)/z0))^2`` (phase 1's law, without the 1/spacing)."""
    return _wall(d_spacing, z0) * np.asarray(d_spacing, np.float64)


def check_mesh_identity(expected, morph, *, source="the buildings product"):
    """Refuse a product built on another mesh; name what it was built on.

    ``expected`` is the mesh's identity (None: not known, nothing to compare).
    A product with no recorded identity (built before the product carried
    one, or not through VoronoiGrid) cannot be checked: it is accepted with a
    warning, and the receipt says it was unverified.  Returns True when the
    identity was verified.
    """
    got = (getattr(morph, "receipt", None) or {}).get("mesh_identity")
    if expected is None:
        return False
    if got is None:
        import warnings
        warnings.warn(f"{source} records no mesh identity (built before products carried one): "
                      "it is accepted on its shape alone; rebuild it through VoronoiGrid so a product "
                      "from another mesh of the same size is refused", stacklevel=2)
        return False
    if got != expected:
        raise ValueError(f"{source} was built on another mesh (mesh_identity {str(got)[:16]}..., this run's "
                         f"mesh {str(expected)[:16]}...): same shape, different cells; build the product "
                         "for this mesh")
    return True


def preflight_product(settings: dict, mesh) -> None:
    """Before the device upload: refuse a product built on another mesh.

    ``mesh`` is the prepared host mesh (``arrays`` by MPAS name).  Only a
    product that is the mesh's own width is compared here; any other width,
    and the padded regional layout, are left to :func:`attach`, which sees the
    resident mesh.
    """
    from pathlib import Path

    from woof.static.buildings import mesh_identity, read_product

    path = Path(settings["obstacle_file"])
    if not path.is_file():
        raise FileNotFoundError(f"--obstacle-file {str(path)!r} does not exist")
    morph = read_product(path)
    a = mesh.arrays
    if morph.shape != (1, int(np.asarray(a["areaCell"]).size)):
        return
    check_mesh_identity(mesh_identity(a["latCell"], a["lonCell"], a["areaCell"]), morph,
                        source=f"--obstacle-file {str(path)!r}")


def _solid_layers(mesh: HostMesh, morph, settings: ObstacleSettings):
    """The product on the mesh's cells and its solid layers.

    Returns ``(morph, verified, z_w, dz, valid, phi, solid)``: ``phi`` the
    layer fractions (zero off the valid cells), ``solid`` where ``phi``
    reaches ``obstacle_solid_fraction``.
    """
    nc = mesh.n_cells
    own = nc if mesh.n_product_cells is None else int(mesh.n_product_cells)
    if tuple(morph.shape) not in ((1, nc), (1, own)):
        raise ValueError(f"the buildings product is {tuple(morph.shape)}; this mesh "
                         f"needs a hex product of shape (1, {own}) "
                         "(woof.static.buildings.VoronoiGrid)")
    verified = check_mesh_identity(mesh.mesh_identity, morph)
    if own < nc and tuple(morph.shape) == (1, own):
        # a limited-area run's padded column is never an obstacle
        from woof.static.buildings import scatter_cells
        morph = scatter_cells(morph, np.arange(own), nc)
    z_w = np.asarray(mesh.z_w, np.float64)
    nlev = z_w.shape[0] - 1
    dz = np.diff(z_w, axis=0)
    valid = np.asarray(mesh.valid_cell, bool)
    phi = np.zeros((nlev, nc))
    for k in range(nlev):
        phi[k] = morph.solid_fraction(z_w[k][None], z_w[k + 1][None])[0]
    phi = np.clip(phi * valid[None], 0.0, 1.0)
    solid = phi >= float(settings.obstacle_solid_fraction)
    return morph, verified, z_w, dz, valid, phi, solid


def build_coefficients(mesh: HostMesh, morph, settings: ObstacleSettings, *,
                       ground_wall: bool = False):
    """Host face coefficients.

    Returns ``(edges, wfaces, receipt)``; ``edges`` is ``(flat k*nEdges+e,
    a, b)`` and ``wfaces`` ``(flat k*nCells+c, a, b)``, only faces with
    ``a > 0`` or ``b > 0``.
    """
    nc, ne = mesh.n_cells, mesh.n_edges
    morph, verified, z_w, dz, valid, phi, solid = _solid_layers(mesh, morph, settings)
    nlev = z_w.shape[0] - 1
    volume = (phi * dz).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(volume[None] > 0, phi / volume[None], 0.0)
    open_cell = ~solid
    z0 = float(settings.obstacle_wall_z0)
    relax = float(settings.obstacle_relax_factor)
    cd = float(settings.obstacle_drag_coefficient)

    coe = np.asarray(mesh.cells_on_edge, np.int64)
    eoc = np.asarray(mesh.edges_on_cell, np.int64)
    neoc = np.asarray(mesh.n_edges_on_cell, np.int64)
    angle = np.asarray(mesh.angle_edge, np.float64)
    inside = (coe >= 0) & (coe < nc)
    c1 = np.where(inside[:, 0], coe[:, 0], 0)
    c2 = np.where(inside[:, 1], coe[:, 1], 0)
    edge_ok = inside.all(axis=1) & valid[c1] & valid[c2]

    # Per (cell, slot): the wall across that slot's edge, per unit volume of
    # the cell, and the cell beyond it.
    max_edges = eoc.shape[1]
    slot_used = np.arange(max_edges)[None, :] < neoc[:, None]
    slot_edge = np.where(slot_used, eoc, 0)
    other = np.where(coe[slot_edge, 0] == np.arange(nc)[:, None],
                     coe[slot_edge, 1], coe[slot_edge, 0])
    other_ok = slot_used & (other >= 0) & (other < nc)
    other = np.where(other_ok, other, 0)
    dc = np.asarray(mesh.dc_edge, np.float64)
    dv = np.asarray(mesh.dv_edge, np.float64)
    area = np.asarray(mesh.area_cell, np.float64)
    # Wall laws only where a wall stands (and z0 is checked only there): an
    # edge to a cell that is solid in some layer, a layer over a solid one,
    # and the ground row when asked.  A padded column's zero dz, or a thin
    # layer or short edge far from any building, is never evaluated.
    any_solid = solid.any(axis=0)
    touched = np.unique(slot_edge[other_ok & valid[:, None] & any_solid[other]])
    law = np.zeros(ne)
    law[touched] = _wall_law(dc[touched], z0)
    wall = np.where(other_ok, law[slot_edge] * dv[slot_edge] / area[:, None], 0.0)
    needs_wz = np.zeros((nlev, nc), bool)              # (nlev, nc), per metre
    needs_wz[1:] = solid[:-1] & valid[None] & open_cell[1:]
    if ground_wall:
        needs_wz[0] = valid & open_cell[0]
    wz = np.zeros((nlev, nc))
    wz[needs_wz] = _wall(dz[needs_wz], z0)
    slot_angle = angle[slot_edge]

    frontal = []
    for side in (c1, c2):
        frontal.append(np.abs(np.cos(angle)) * np.asarray(morph.frontal_x, np.float64)[0][side]
                       + np.abs(np.sin(angle)) * np.asarray(morph.frontal_y, np.float64)[0][side])
    # |sin(t_e - t_e')| for each edge against each slot of each side cell.
    sin_side = [np.abs(np.sin(angle[:, None] - slot_angle[side])) for side in (c1, c2)]

    edge_a = np.zeros((nlev, ne))
    edge_b = np.zeros((nlev, ne))
    w_a = np.zeros((nlev + 1, nc))
    w_b = np.zeros((nlev + 1, nc))
    lateral = np.zeros((nlev, nc))
    for k in range(nlev):
        s = solid[k]
        nb_solid = s[other] & other_ok
        lateral[k] = (wall * nb_solid).sum(axis=1)
        chi = (s[c1] | s[c2]) & edge_ok
        edge_a[k] = relax * chi
        porous = 0.5 * cd * (frontal[0] * share[k, c1] * open_cell[k, c1]
                             + frontal[1] * share[k, c2] * open_cell[k, c2])
        side_walls = 0.5 * ((wall[c1] * nb_solid[c1] * sin_side[0]).sum(axis=1)
                            + (wall[c2] * nb_solid[c2] * sin_side[1]).sum(axis=1))
        if k > 0:
            below = solid[k - 1]
            roof = 0.5 * (below[c1] * wz[k, c1] + below[c2] * wz[k, c2])
        elif ground_wall:
            roof = 0.5 * (wz[0, c1] + wz[0, c2])
        else:
            roof = 0.0
        edge_b[k] = np.where(chi | ~edge_ok, 0.0, porous + side_walls + roof)
    w_a[1:nlev] = relax * (solid[:-1] | solid[1:]) * valid[None]
    w_b[1:nlev] = (w_a[1:nlev] == 0) * 0.5 * (lateral[:-1] + lateral[1:]) * valid[None]

    w_used = ((w_a > 0) | (w_b > 0)).any(axis=0)
    if (edge_a > 0).any() or (edge_b > 0).any() or w_used.any():
        used = (edge_a > 0) | (edge_b > 0)
        spacing = float(dc[used.any(axis=0)].max()) if used.any() else 0.0
        if w_used.any():
            # A vertical-only attachment stands on its cell's incident edges too.
            cell_dc = np.where(slot_used, dc[slot_edge], 0.0).max(axis=1)
            spacing = max(spacing, float(cell_dc[w_used].max()))
        if spacing > MAX_SPACING_M:
            raise ValueError(
                f"obstacles on edges with dcEdge up to {spacing:.0f} m: resolved obstacles "
                f"need a mesh finer than {MAX_SPACING_M:.0f} m where they stand; use the "
                "urban canopy schemes (sf_urban_physics) on coarser meshes")

    def listed(a, b):
        hit = np.flatnonzero((a.ravel() > 0) | (b.ravel() > 0))
        return (hit.astype(np.int32), a.ravel()[hit].astype(np.float32),
                b.ravel()[hit].astype(np.float32))

    edges = listed(edge_a, edge_b)
    wfaces = listed(w_a, w_b)
    receipt = dict(
        solid_cells=int(solid.sum()),
        porous_cells=int(((phi > 0) & ~solid).sum()),
        building_volume_column_sum_m=float(volume.sum()),
        faces=[int(edges[0].size), int(wfaces[0].size)],
        max_layer_fraction=float(phi.max()) if phi.size else 0.0,
        ground_wall=bool(ground_wall), mesh_identity_verified=bool(verified))
    return edges, wfaces, receipt


@dataclass
class HeatCells:
    """Host list of heated (layer, cell)s, flat ``k * nCells + c``.

    ``ts`` and ``aov`` are ``(n, maxEdges + 1)``: slot ``s < maxEdges`` the
    facade across the cell's ``s``-th edge, the last slot the roof below;
    ``ts`` in K (0: no surface there), ``aov`` the surface's area over the
    cell layer's volume (1/m).  Idealised cases may rewrite ``ts`` per face
    (heat one wall) before :func:`attach` uploads it.
    """

    cell: np.ndarray
    ts: np.ndarray
    aov: np.ndarray
    dz: np.ndarray
    receipt: dict


def build_heat_cells(mesh: HostMesh, morph, settings: ObstacleSettings) -> HeatCells:
    """The fluid layers with a solid cell across an edge (a facade, area
    ``dvEdge dz``) or directly below (a roof, area ``areaCell``).

    The ground, ceilings under overhangs and porous cells' sub-grid facades
    exchange nothing (the WRF route's v1 rules).  Facades take
    ``obstacle_wall_temperature``, roofs ``obstacle_roof_temperature``.
    """
    _, _, _, dz, valid, _, solid = _solid_layers(mesh, morph, settings)
    nc = mesh.n_cells
    nlev = dz.shape[0]
    coe = np.asarray(mesh.cells_on_edge, np.int64)
    eoc = np.asarray(mesh.edges_on_cell, np.int64)
    neoc = np.asarray(mesh.n_edges_on_cell, np.int64)
    max_edges = eoc.shape[1]
    slot_used = np.arange(max_edges)[None, :] < neoc[:, None]
    slot_edge = np.where(slot_used, eoc, 0)
    other = np.where(coe[slot_edge, 0] == np.arange(nc)[:, None],
                     coe[slot_edge, 1], coe[slot_edge, 0])
    other_ok = slot_used & (other >= 0) & (other < nc)
    other = np.where(other_ok, other, 0)
    facade_aov = np.where(other_ok, np.asarray(mesh.dv_edge, np.float64)[slot_edge]
                          / np.asarray(mesh.area_cell, np.float64)[:, None], 0.0)
    facade = solid[:, other] & other_ok[None] & ~solid[:, :, None]     # (nlev, nc, maxEdges)
    roof = np.zeros((nlev, nc), bool)
    roof[1:] = solid[:-1] & ~solid[1:]
    hit = facade.any(axis=2) | roof
    k, c = np.nonzero(hit)
    cell = (k * nc + c).astype(np.int64)
    faces = np.concatenate([facade[k, c], roof[k, c][:, None]], axis=1)
    temperature = np.array([settings.obstacle_wall_temperature] * max_edges
                           + [settings.obstacle_roof_temperature], np.float64)
    ts = np.where(faces, temperature[None], 0.0).astype(np.float32)
    layer = dz[k, c]
    with np.errstate(divide="ignore"):
        roof_aov = np.where(roof[k, c], 1.0 / layer, 0.0)
    aov = np.where(faces, np.concatenate([facade_aov[c], roof_aov[:, None]], axis=1),
                   0.0).astype(np.float32)
    area = np.asarray(mesh.area_cell, np.float64)
    facade_area = float((facade[k, c] * np.asarray(mesh.dv_edge, np.float64)[slot_edge[c]]
                         * layer[:, None]).sum())
    receipt = dict(
        heated_cells=int(cell.size), facade_faces=int(faces[:, :-1].sum()),
        roof_faces=int(faces[:, -1].sum()), facade_area_m2=facade_area,
        roof_area_m2=float((roof[k, c] * area[c]).sum()),
        wall_temperature_k=float(settings.obstacle_wall_temperature),
        roof_temperature_k=float(settings.obstacle_roof_temperature),
        levels=[int(k.min()), int(k.max())] if cell.size else [])
    return HeatCells(cell=cell.astype(np.int32), ts=ts, aov=aov,
                     dz=layer.astype(np.float32), receipt=receipt)


@dataclass
class HexHeat:
    """Device heated-cell lists for ``obstacle_heat_mesh``."""

    cell: object
    ts: object
    aov: object
    dz: object
    count: int
    nslot: int
    z0: float
    #: the qv row of the scalar block, or -1 on a dry run (theta_m = theta)
    qv_index: int
    #: optional (count, nslot) device buffer the kernel writes each face's
    #: flux into (W m-2, positive into the surface); None in forecasts.
    flux_out: object = None
    launches: int = 0
    #: obstacle_heat_opt = 2: the facets (woof.core.obstacle_facets.Facets)
    #: and each slot's wall-normal distance (half dcEdge; device).
    facets: object = None
    dist: object = None
    #: RK stages per dynamics subcycle (three for either MPAS order), and
    #: the stage calls so far.
    stages: int = 3
    stage_calls: int = 0
    #: The facets' ray geometry (woof.hex.facet_radiation.MeshRays) when
    #: attached with the host mesh, and the physics seam's PhysicsDriver
    #: the WOOF-physics route hands over every step (None: no radiation).
    rays: object = None
    physics: object = None


@dataclass
class HexObstacles:
    """Device face lists and the mesh tables the two kernels read."""

    edges: tuple
    wfaces: tuple
    cells_on_edge: object
    edges_on_cell: object
    n_edges_on_cell: object
    ke_weight: object
    shape: tuple                   # (nlev, nEdges, nCells, maxEdges)
    cache: object
    receipt: dict = field(default_factory=dict)
    #: host launch calls; a captured subcycle graph replays them uncounted.
    launches: int = 0
    #: obstacle_heat_opt = 1's heated cells (HexHeat), else None.
    heat: object = None

    def _kernel(self, name):
        return self.cache.raw_kernel(name, _CUDA_SOURCE, module_key="hexcore.obstacles")

    def apply_edges(self, tend_ru, rho_u, normal_velocity, tangential_velocity, w, *, dt):
        face, a, b = self.edges
        if face.size == 0:
            return
        nlev, ne, nc, _ = self.shape
        self._kernel("hex_obstacle_edges_f32")(
            ((face.size + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
            (np.int32(nlev), np.int32(ne), np.int32(nc), np.int32(face.size),
             np.float32(dt), face, a, b, self.cells_on_edge, normal_velocity,
             tangential_velocity, w, rho_u, tend_ru))
        self.launches += 1

    def apply_wfaces(self, tend_rw, rho_w, normal_velocity, w, *, dt):
        face, a, b = self.wfaces
        if face.size == 0:
            return
        nlev, ne, nc, max_edges = self.shape
        self._kernel("hex_obstacle_wfaces_f32")(
            ((face.size + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
            (np.int32(nlev), np.int32(ne), np.int32(nc), np.int32(max_edges),
             np.int32(face.size), np.float32(dt), face, a, b,
             self.n_edges_on_cell, self.edges_on_cell, self.ke_weight,
             normal_velocity, w, rho_w, tend_rw))
        self.launches += 1

    def apply_heat(self, tend_rt, state, diag, zz, *, dt):
        """The obstacle surfaces' sensible heat onto the stage's coupled
        ``rho_zz theta_m`` tendency (``state`` the stage's prognostic state,
        ``diag`` its diagnostics: ``theta_m``, ``exner``, ``normal_velocity``).
        The dycore calls it once per RK stage of each dynamics subcycle;
        after a subcycle's last stage (every ``heat.stages``-th call)
        obstacle_heat_opt = 2 steps its facets' slabs over ``dt``, the
        subcycle's step."""
        heat = self.heat
        if heat is None or heat.count == 0:
            return
        from woof.core.obstacles import _heat_module
        from .cuda_gwdo_v841 import CP_F32
        from .cuda_physics_v841 import RV_OVER_RD_F32

        nlev, ne, nc, max_edges = self.shape
        qv = state.scalars[heat.qv_index] if heat.qv_index >= 0 else diag.theta_m
        if heat.facets is not None:
            from woof.core import obstacle_facets
            d = heat.facets.device
            obstacle_facets._module().get_function("obstacle_facet_heat_mesh")(
                ((heat.count + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
                    np.int32(heat.count), np.int32(heat.nslot), np.int32(nc), np.int32(ne),
                    np.int32(max_edges), np.int32(heat.qv_index >= 0),
                    np.int32(obstacle_facets.NODES), np.float32(heat.z0), RV_OVER_RD_F32,
                    CP_F32, heat.cell, d["slot_face"], heat.aov, heat.dist, heat.dz,
                    d["t_hi"], d["t_lo"], self.edges_on_cell, self.n_edges_on_cell,
                    self.ke_weight, diag.normal_velocity, diag.theta_m, qv, diag.exner,
                    state.rho, zz, tend_rt, d["hflux"]))
            heat.stage_calls += 1
            if heat.stage_calls % heat.stages == 0:
                lw_on = False
                if heat.rays is not None:
                    # Shortwave at each radiation call, longwave every step
                    # (woof.hex.facet_radiation).
                    from . import facet_radiation
                    lw_on = facet_radiation.update(_cupy(), heat.facets, heat.rays,
                                                   heat.physics)
                obstacle_facets.step(heat.facets, dt, lw_on=lw_on)
            heat.launches += 1
            return
        _heat_module().get_function("obstacle_heat_mesh")(
            ((heat.count + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
                np.int32(heat.count), np.int32(heat.nslot), np.int32(nc), np.int32(ne),
                np.int32(max_edges), np.int32(heat.qv_index >= 0), np.float32(dt),
                np.float32(heat.z0), RV_OVER_RD_F32, CP_F32,
                heat.cell, heat.ts, heat.aov, heat.dz, self.edges_on_cell,
                self.n_edges_on_cell, self.ke_weight, diag.normal_velocity,
                diag.theta_m, qv, diag.exner, state.rho, zz, tend_rt,
                0 if heat.flux_out is None else heat.flux_out))
        heat.launches += 1


def host_mesh_from_driver(driver) -> HostMesh:
    """Host copies of the resident mesh and level heights (once, at attach)."""
    cp = driver.cp
    mesh = driver.atmosphere.mesh
    get = lambda value: np.asarray(cp.asnumpy(value))
    nc = int(mesh.n_cells)
    zgrid = get(driver.atmosphere.vertical.zgrid).astype(np.float64)
    if zgrid.ndim != 2 or zgrid.shape[1] != nc:
        raise ValueError(f"zgrid {zgrid.shape} does not hold the mesh's {nc} cells")
    valid = np.ones(nc, bool)
    n_product = None
    regional = getattr(driver, "regional_v841", None)
    if regional is not None:
        # A limited-area mesh keeps every boundary ring (bdyMaskCell > 0),
        # the padded column and one more ring free of obstacles, as phase 1
        # keeps the relaxation zone plus one.
        solve = int(regional.n_cells_solve)
        valid[solve:] = False
        n_product = solve
        mask = get(regional.masks.bdy_mask_cell).ravel()
        valid[:mask.size] &= mask[:nc] == 0
    eoc = get(mesh.edges_on_cell)
    if eoc.shape[0] != nc:
        raise ValueError("the resident edgesOnCell is not (nCells, maxEdges)")
    coe = get(mesh.cells_on_edge).reshape(-1, 2)
    if regional is not None:
        neoc = get(mesh.n_edges_on_cell)
        used = np.arange(eoc.shape[1])[None, :] < neoc[:, None]
        pair = coe[np.where(used, eoc, 0)]                       # (nc, maxEdges, 2)
        inside = (pair >= 0) & (pair < nc)
        near_invalid = (inside & ~valid[np.clip(pair, 0, nc - 1)]) | ~inside
        valid &= ~(near_invalid.any(axis=2) & used).any(axis=1)
    from woof.static.buildings import mesh_identity
    n_real = int(regional.n_cells_solve) if regional is not None else nc
    identity = mesh_identity(get(mesh.lat_cell)[:n_real], get(mesh.lon_cell)[:n_real],
                             get(mesh.area_cell)[:n_real])
    return HostMesh(
        mesh_identity=identity, n_product_cells=n_product,
        cells_on_edge=coe,
        edges_on_cell=eoc, n_edges_on_cell=get(mesh.n_edges_on_cell),
        dc_edge=get(mesh.dc_edge), dv_edge=get(mesh.dv_edge),
        area_cell=get(mesh.area_cell), angle_edge=get(mesh.angle_edge),
        z_w=zgrid - zgrid[0][None], valid_cell=valid)


#: Receipt keys that make up a checkpoint's obstacle identity: the physics
#: settings and the product's bytes.  The product's path is not identity (the
#: sha256 binds the content), as obs_nudging leaves its input path out.
IDENTITY_KEYS = ("obstacle_opt", "obstacle_solid_fraction", "obstacle_relax_factor",
                 "obstacle_drag_coefficient", "obstacle_wall_z0", "product_sha256")


def checkpoint_identity(driver) -> dict | None:
    """The obstacle identity of ``driver``'s run, or None when none is applied.

    An attached product with no obstacle face leaves ``driver.obstacles``
    None (bitwise the off run), so it carries no identity either.
    """
    attached = getattr(driver, "obstacles", None)
    if attached is None:
        return None
    return {key: attached.receipt.get(key) for key in _identity_keys(attached.receipt)}


def _identity_keys(identity) -> tuple:
    """IDENTITY_KEYS, plus HEAT_KEYS when the heat is on (an off run's
    identity, and every checkpoint written before the heat existed, keep
    the keys they had)."""
    if identity and identity.get("obstacle_heat_opt") == 2:
        return IDENTITY_KEYS + HEAT_KEYS + FACET_KEYS
    if identity and identity.get("obstacle_heat_opt"):
        return IDENTITY_KEYS + HEAT_KEYS
    return IDENTITY_KEYS


def check_restart_identity(driver, carried) -> None:
    """Refuse a restart whose obstacles differ from the checkpoint's.

    ``carried`` is the checkpoint's ``obstacles`` entry (None: written with
    none).  On to off, off to on, another product or other settings all
    refuse by name: the continuation would not be the run the checkpoint
    started.
    """
    from woof.hex.errors import ConfigurationRefusal

    run = checkpoint_identity(driver)
    if run == carried:
        return
    def describe(identity):
        if identity is None:
            return "obstacles off"
        return ", ".join(f"{k}={identity.get(k)!r}" for k in _identity_keys(identity)[1:])
    raise ConfigurationRefusal(
        "obstacle_opt", 0 if run is None else 1,
        f"the checkpoint was written with {describe(carried)} and this run has {describe(run)}; "
        "a restart continues the run it was written by",
        "--obstacle-opt/--obstacle-file and the obstacle settings the checkpoint was written with "
        "(or none, for a checkpoint written without obstacles)")


def refuse_driver(driver) -> None:
    """Name a driver whose RK stage loop is not the shared one."""
    from .cuda_driver import CudaDryDycoreDriver

    if not isinstance(driver, CudaDryDycoreDriver):
        raise ValueError(f"--obstacle-opt acts in the resident hex dycore driver; "
                         f"{type(driver).__name__} is not one")
    if (type(driver)._advance_dynamics_subcycle_v841
            is not CudaDryDycoreDriver._advance_dynamics_subcycle_v841
            and not getattr(type(driver), "obstacles_subcycle", False)):
        raise ValueError(f"--obstacle-opt: the {type(driver).__name__} dycore runs its own RK "
                         "stage loop, which does not carry the obstacle tendency (the RRFS fork "
                         "dycore is a follow-up); run the MPAS-A dycore")
    if driver.source_release == "v8.2.3":
        raise ValueError("--obstacle-opt needs the v8.4.1+ dycore lane")


def _cupy():
    import cupy
    return cupy


def attach(driver, settings: ObstacleSettings, morph=None, *, ground_wall=False,
           host_mesh: HostMesh | None = None, qv_index: int | None = None,
           ray_mesh=None):
    """Build the faces and set ``driver.obstacles``; returns the receipt.

    ``morph`` defaults to ``settings.obstacle_file``.  A product with no
    obstacle face attaches nothing (``driver.obstacles`` stays None).
    ``qv_index`` is the qv row of the scalar block the heat divides theta_m
    by; None takes it from the driver's WOOF-physics config (the MPAS suite
    route passes its own scalar names' qv row).
    """
    refuse_driver(driver)
    if getattr(driver, "subcycle_graphs", None) is not None:
        raise RuntimeError("--obstacle-opt attaches before the subcycle graphs: a captured graph "
                           "would replay without the obstacle work")
    digest = None
    if morph is None:
        from pathlib import Path

        from woof.file_digest import sha256_file
        from woof.static.buildings import read_product
        path = Path(settings.obstacle_file)
        if not path.is_file():
            raise FileNotFoundError(f"--obstacle-file {str(path)!r} does not exist")
        digest = sha256_file(path, block_bytes=1024 * 1024)
        morph = read_product(path)
        if sha256_file(path, block_bytes=1024 * 1024) != digest:
            raise RuntimeError(f"obstacle_file {str(path)!r} changed while it was read")
    mesh = host_mesh_from_driver(driver) if host_mesh is None else host_mesh
    edges, wfaces, receipt = build_coefficients(mesh, morph, settings,
                                                ground_wall=ground_wall)
    receipt.update(settings.as_dict(), product_sha256=digest,
                   sources=list(getattr(morph, "sources", ())))
    if edges[0].size + wfaces[0].size == 0:
        driver.obstacles = None
        return receipt
    heat_cells = None
    if settings.obstacle_heat_opt:
        from .cuda_driver import CudaDryDycoreDriver
        if (type(driver)._advance_dynamics_subcycle_v841
                is not CudaDryDycoreDriver._advance_dynamics_subcycle_v841
                and not getattr(type(driver), "obstacles_heat_subcycle", False)):
            # A dycore with its own stage loop may carry the momentum terms (obstacles_subcycle) but not the
            # heat hook, which sits in the shared loop's theta tendency; one that runs the shared loop
            # declares obstacles_heat_subcycle.
            raise ValueError(f"obstacle_heat_opt: the {type(driver).__name__} dycore runs its own RK stage loop, "
                             "which does not carry the obstacle heat; run the MPAS-A dycore")
        heat_cells = build_heat_cells(mesh, morph, settings)
        receipt["heat"] = heat_cells.receipt
    cp = driver.cp
    eoc = np.ascontiguousarray(mesh.edges_on_cell, np.int32)
    neoc = np.ascontiguousarray(mesh.n_edges_on_cell, np.int32)
    used = np.arange(eoc.shape[1])[None, :] < neoc[:, None]
    slot = np.where(used, eoc, 0)
    weight = np.where(used, 0.5 * np.asarray(mesh.dc_edge, np.float64)[slot]
                      * np.asarray(mesh.dv_edge, np.float64)[slot]
                      / np.asarray(mesh.area_cell, np.float64)[:, None], 0.0)
    nlev = mesh.z_w.shape[0] - 1
    driver.obstacles = HexObstacles(
        edges=tuple(cp.asarray(x) for x in edges),
        wfaces=tuple(cp.asarray(x) for x in wfaces),
        cells_on_edge=cp.asarray(np.ascontiguousarray(
            np.clip(mesh.cells_on_edge, 0, mesh.n_cells - 1), np.int32)),
        edges_on_cell=cp.asarray(np.ascontiguousarray(slot, np.int32)),
        n_edges_on_cell=cp.asarray(neoc),
        ke_weight=cp.asarray(np.ascontiguousarray(weight, np.float32)),
        shape=(nlev, mesh.n_edges, mesh.n_cells, int(eoc.shape[1])),
        cache=driver.cache, receipt=receipt)
    if heat_cells is not None and heat_cells.cell.size:
        driver.obstacles.heat = HexHeat(
            cell=cp.asarray(heat_cells.cell), ts=cp.asarray(heat_cells.ts),
            aov=cp.asarray(heat_cells.aov), dz=cp.asarray(heat_cells.dz),
            count=int(heat_cells.cell.size), nslot=int(heat_cells.ts.shape[1]),
            z0=float(settings.obstacle_wall_z0),
            qv_index=_qv_index(driver) if qv_index is None else int(qv_index))
        if settings.obstacle_heat_opt == 2:
            # The facet energy balance (woof.core.obstacle_facets): each
            # surface a facet with its slab, keyed (k nCells + c) nslot + slot.
            from woof.core import obstacle_facets
            facets = obstacle_facets.build(heat_cells, settings, None)
            facets.upload()
            c = heat_cells.cell.astype(np.int64) % mesh.n_cells
            dist = np.zeros(heat_cells.ts.shape, np.float32)
            dist[:, :-1] = 0.5 * np.asarray(mesh.dc_edge, np.float64)[slot[c]]
            driver.obstacles.heat.facets = facets
            driver.obstacles.heat.dist = cp.asarray(np.ascontiguousarray(dist))
            # RKSchedule.from_mpas builds three stages for either
            # config_time_integration_order (order 2: dt/2, dt/2, dt).
            driver.obstacles.heat.stages = 3
            if ray_mesh is not None:
                # The facets' rays over the mesh (shortwave, longwave, view
                # factors; woof.hex.facet_radiation): the host mesh's centres.
                from . import facet_radiation
                solid = _solid_layers(mesh, morph, settings)[6]
                driver.obstacles.heat.rays = facet_radiation.attach(
                    cp, facets, heat_cells, ray_mesh, mesh, solid,
                    n_real=mesh.n_product_cells)
            receipt["facets"] = facets.receipt
    return receipt


def checkpoint_facets(driver) -> dict | None:
    """obstacle_heat_opt = 2's facet records (key, temperature pair) for a
    checkpoint, or None."""
    heat = getattr(getattr(driver, "obstacles", None), "heat", None)
    if heat is None or heat.facets is None:
        return None
    records = heat.facets.records()
    if heat.rays is not None:
        # The shortwave held since the last radiation call (a resume holds
        # it until the next call, as the unbroken run does).
        records["q_sw"] = np.asarray(heat.facets.device["q_sw"].get())
    return records


def install_facets(driver, carried) -> None:
    """A checkpoint's facet records into the attached facets, by key; a
    checkpoint without them under obstacle_heat_opt = 2 (or the reverse)
    refuses by name."""
    from woof.hex.errors import ConfigurationRefusal
    heat = getattr(getattr(driver, "obstacles", None), "heat", None)
    facets = None if heat is None else heat.facets
    if facets is None and carried is None:
        return
    declaration = ("--obstacle-heat-opt and the obstacle product the checkpoint was "
                   "written with")
    if facets is None or carried is None:
        raise ConfigurationRefusal(
            "obstacle_heat_opt", 2 if facets is not None else 0,
            "the checkpoint's obstacle facets do not match this run's "
            f"(checkpoint {'with' if carried is not None else 'without'} facet "
            f"records, run {'with' if facets is not None else 'without'} facets)",
            declaration)
    try:
        facets.install({name: np.asarray(value) for name, value in carried.items()
                        if name != "q_sw"})
    except RuntimeError as error:
        raise ConfigurationRefusal("obstacle_heat_opt", 2, str(error), declaration) from error
    if heat.rays is not None and "q_sw" in carried:
        import cupy as cp
        facets.device["q_sw"] = cp.asarray(np.asarray(carried["q_sw"], np.float32))


def _qv_index(driver) -> int:
    """The qv row of the run's scalar block, -1 on a dry run (whose theta_m
    is theta).  The WOOF-physics configs name their rows; a moist dycore-only
    run (``config_moist_physics`` on the regional runtime's one-species block)
    holds qv in row 0, the row its moist coefficients read
    (cuda_regional_forecast_v841.moist_coefficients)."""
    from .config_v841 import V841MpasColumnPhysicsConfig

    config = driver.config
    if not isinstance(config, V841MpasColumnPhysicsConfig):
        return 0 if bool(getattr(config, "config_moist_physics", False)) else -1
    from .arwen_les import model_row

    names = tuple(model_row(config).names())
    if "qv" not in names:
        raise ValueError("obstacle_heat_opt: the run's scalar block carries no qv to separate theta "
                         "from theta_m")
    return names.index("qv")


__all__ = ["DEFAULTS", "HEAT_KEYS", "HeatCells", "HexHeat", "HexObstacles", "HostMesh",
           "ObstacleSettings", "attach", "build_heat_cells",
           "IDENTITY_KEYS", "build_coefficients", "check_mesh_identity", "check_restart_identity",
           "checkpoint_identity", "host_mesh_from_driver", "preflight_product", "refuse_driver"]
