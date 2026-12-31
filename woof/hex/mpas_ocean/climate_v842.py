"""MPAS-Ocean v8.4.2's climate analysis members (:mod:`.analysis_v842` runs them on its alarms and streams).

Each member of :data:`MEMBERS` is a class: ``__init__(pools, config, configs)`` is the member's ``ocn_init_*``
(and every refusal), ``compute()`` its ``ocn_compute_*``, in place on its Registry var_struct's pool. The kernels
are in ``analysis_v842.cu``: a sum over cells or edges is one thread per output word, looping in MPAS's
block-local order. ``tests/test_mpas_ocean_climate_members.py`` holds them word for word to v8.4.2's own
``ocean_model`` in exact mode (fixture ``mpas_ocean_native_climate``).

highFrequencyOutput (``mpas_ocn_high_frequency_output.F``): fields at the surface, at the level just above 250 m
and at the bottom, their zonal and meridional parts, tracers averaged between 0, 100, 250, 700 and 2000 m and the
bottom, the barotropic speed and the column-integrated speed. The barotropic and baroclinic parts are filled with
``config_time_integrator = 'split_explicit'`` only (0 otherwise), as in v8.4.2.

Corrections (QUIRKS.md; ``'v842'`` in exact mode):

- ``woof_hf_level_search`` ('grid'): a depth the reference grid does not reach takes the deepest level. v8.4.2
  takes level 1, so on a grid of 1000 m its "2000 m to bottom" averages levels 2 to the bottom and its "700 to
  2000 m" one level. A first level deeper than 250 m gives v8.4.2 level 0 (outside the arrays: refused in exact
  mode) and level 1 here.
- ``woof_hf_layer_average_weight`` ('layer'): the 100 to 250 m average weights its first level by that level's
  thickness; v8.4.2 by the one above.
- ``woof_hf_dry_edge_velocity`` ('zero'): the normal velocities picked at a level below an edge's sea floor are 0, as
  after any step. v8.4.2's cold start holds -1e34 there, which its rotations and cell means then sum (NaN at RKIND 4).
- ``woof_hf_transport_divergence`` ('computed'): ``divergenceTransportVelAt250m`` is the divergence of
  normalTransportVelocity; v8.4.2 declares and writes it and never computes it (0).
"""
from __future__ import annotations

import numpy as np

from woof import quirk_corrections

from . import stream_io_v842 as sio
from .tend_v842 import PRECISIONS, _precision_of

HF_LEVEL_KEY = "woof_hf_level_search"
HF_WEIGHT_KEY = "woof_hf_layer_average_weight"
HF_DRY_KEY = "woof_hf_dry_edge_velocity"
HF_DIVERGENCE_KEY = "woof_hf_transport_divergence"
_i32 = np.int32


def _corrected(configs: dict, key: str, corrected: str, reason: str) -> bool:
    """Whether ``key`` takes its corrected value (``'v842'`` keeps v8.4.2's words)."""
    value = quirk_corrections.option(configs, key)
    if value not in ("v842", corrected):
        sio._refuse(key, value, reason, f"{key} = 'v842' | '{corrected}'")
    return value == corrected


def _launch(precision: str, name: str, n: int, args: tuple) -> None:
    from . import analysis_v842
    analysis_v842._launch(precision, name, n, args)


class _Member:
    name = ""

    def __init__(self, *, pools: dict, config: dict, configs: dict):
        self.pools, self.config, self.configs = pools, config, configs
        self.mesh, self.state, self.diagnostics = pools["mesh"], pools["state"], pools["diagnostics"]
        self.precision = _precision_of(self.state["layerThickness"])
        self.real = PRECISIONS[self.precision]
        m = self.mesh
        self.n_cells, self.n_edges, self.n_vertices, self.n_levels = (
            int(m[k]) for k in ("nCells", "nEdges", "nVertices", "nVertLevels"))

    def launch(self, name: str, n: int, *args) -> None:
        _launch(self.precision, name, n, args)

    def refuse(self, value, reason: str, declaration: str, option: str = "enable"):
        sio._refuse(f"config_AM_{self.name}_{option}", value, reason, declaration)

    def active_tracers(self):
        """activeTracers, refused where v8.4.2 does not allocate it."""
        tracers = self.pools["tracers"].get("activeTracers")
        if tracers is None:
            self.refuse(True, "v8.4.2 reads activeTracers, which this configuration does not allocate",
                        "the member disabled")
        return tracers


# ---------------------------------------------------------------- highFrequencyOutput


def hf_levels(ref_bottom_depth, corrected: bool) -> tuple[int, int, int, int]:
    """The 1-based levels just above 100, 250, 700 and 2000 m. ``corrected``: the last level where the grid does
    not reach the depth, and at least 1; else v8.4.2's (1 there; 0 for 250 m under a first level deeper than it)."""
    ref = np.asarray(ref_bottom_depth)
    real, n = ref.dtype.type, len(ref)
    out, first = [], 2
    for depth in (100.0, 250.0, 700.0, 2000.0):
        level = next((i - 1 for i in range(max(first, 1), n + 1) if ref[i - 1] > real(depth)),
                     n if corrected else 1)
        level = max(level, 1) if corrected else level
        out.append(level)
        first = level
    return tuple(out)


class HighFrequencyOutput(_Member):
    name = "highFrequencyOutput"
    SUFFIX = ("AtSFC", "At250m", "AtBottom")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from . import mesh_init_v842
        m = self.mesh
        search = _corrected(self.configs, HF_LEVEL_KEY, "grid", "a depth the grid does not reach takes v8.4.2's "
                            "level 1 or the deepest level")
        self.weight_above = not _corrected(self.configs, HF_WEIGHT_KEY, "layer", "the 100 to 250 m average weights "
                                           "its first level by the thickness above it (v8.4.2) or its own")
        self.dry_zero = _corrected(self.configs, HF_DRY_KEY, "zero", "an edge below the sea floor has v8.4.2's fill "
                                   "value in the startup record or 0")
        self.divergence = _corrected(self.configs, HF_DIVERGENCE_KEY, "computed", "divergenceTransportVelAt250m "
                                     "stays 0 (v8.4.2) or is computed")
        self.levels = hf_levels(sio._host(m["refBottomDepth"]), search)
        if min(self.levels) < 1:
            self.refuse(True, "the first level is deeper than 250 m: v8.4.2 reads level 0, outside the arrays",
                        f"{HF_LEVEL_KEY} = 'grid', or a grid whose first level ends above 250 m")
        tracers = self.active_tracers()
        if int(tracers.shape[-1]) != 2:
            self.refuse(True, "the member's tracer fields hold temperature and salinity", "two active tracers")
        self.split = self.config["config_time_integrator"] == "split_explicit"
        self.cos, self.sin = mesh_init_v842.edge_angle(mesh=m, configs=self.configs)

    def _pick(self, out, field, n: int, level, *, constituents: int = 1) -> None:
        """out(e) = field(level, e), elements 1..n: ``level`` 1-based, or the array of each element's level."""
        width = int(field.shape[1]) * constituents
        fixed = isinstance(level, int)
        self.launch("ocn_hf_pick_v842", n * constituents, out, field,
                    self.mesh["maxLevelCell"] if fixed else level, _i32(level if fixed else 0), _i32(width),
                    _i32(constituents), _i32(n * constituents))

    def _pick_velocity(self, out, field, level) -> None:
        self._pick(out, field, self.n_edges, level)
        if self.dry_zero:
            self.launch("ocn_hf_dry_edges_v842", self.n_edges, out, _i32(self.n_edges))

    def _tangential(self, out, normal) -> None:
        m = self.mesh
        self.launch("ocn_hf_tangential_v842", self.n_edges, out, normal, m["weightsOnEdge"], m["nEdgesOnEdge"],
                    m["edgesOnEdge"], _i32(self.n_edges), _i32(m["edgesOnEdge"].shape[1]))

    def _rotate(self, zonal, meridional, normal, tangential) -> None:
        self.launch("ocn_hf_rotate_v842", self.n_edges, zonal, meridional, normal, tangential, self.cos, self.sin,
                    _i32(self.n_edges))

    def compute(self) -> None:
        am, d, st, m = self.pools["highFrequencyOutputAM"], self.diagnostics, self.state, self.mesh
        nc, ne, nl = self.n_cells, self.n_edges, self.n_levels
        tracers = self.active_tracers()
        l100, l250, l700, l2000 = self.levels
        # the whole-array copies take the garbage element too
        for out, field, level, n in (
                ("kineticEnergyAt250m", d["kineticEnergyCell"], l250, nc),
                ("relativeVorticityAt250m", d["relativeVorticityCell"], l250, nc),
                ("divergenceAt250m", d["divergence"], l250, nc),
                ("relativeVorticityVertexAt250m", d["relativeVorticity"], l250, self.n_vertices),
                ("kineticEnergyAtSurface", d["kineticEnergyCell"], 1, nc),
                ("vertGMvelocitySFC", d["vertGMBolusVelocityTop"], 1, nc),
                ("vertTransportVelocitySFC", d["vertTransportVelocityTop"], 1, nc),
                ("vertVelSFC", d["vertVelocityTop"], 1, nc),
                ("vertGMvelocityAt250m", d["vertGMBolusVelocityTop"], l250, nc),
                ("vertTransportVelocityAt250m", d["vertTransportVelocityTop"], l250, nc),
                ("vertVelAt250m", d["vertVelocityTop"], l250, nc)):
            self._pick(am[out], field, n + 1, level)
        self._pick(am["activeTracersAtSurface"], tracers, nc + 1, 1, constituents=2)
        self._pick(am["activeTracersAt250m"], tracers, nc + 1, l250, constituents=2)
        self._pick(am["activeTracersAtBottom"], tracers, nc, m["maxLevelCell"], constituents=2)
        for out, field in (("relativeVorticityAtBottom", "relativeVorticityCell"),
                           ("divergenceAtBottom", "divergence"), ("kineticEnergyAtBottom", "kineticEnergyCell"),
                           ("BruntVaisalaFreqTopAtBottom", "BruntVaisalaFreqTop")):
            self._pick(am[out], d[field], nc, m["maxLevelCell"])
        self._pick(am["BruntVaisalaFreqTopAtSFC"], d["BruntVaisalaFreqTop"], nc, 1)
        self._pick(am["BruntVaisalaFreqTopAt250m"], d["BruntVaisalaFreqTop"], nc, l250)
        edge_levels = dict(zip(self.SUFFIX, (1, l250, m["maxLevelEdgeBot"])))
        for suffix, level in edge_levels.items():
            u, t = am[f"normalVel{suffix}"], am[f"tangentialVel{suffix}"]
            self._pick_velocity(u, st["normalVelocity"], level)
            self._pick_velocity(t, d["tangentialVelocity"], level)
            self._rotate(am[f"zonalVel{suffix}"], am[f"meridionalVel{suffix}"], u, t)
            self.launch("ocn_hf_cell_velocity_v842", nc, am[f"zonalAreaWeightedCellVel{suffix}"],
                        am[f"meridionalAreaWeightedCellVel{suffix}"], u, self.cos, self.sin, m["dcEdge"], m["dvEdge"],
                        m["nEdgesOnCell"], m["edgesOnCell"], _i32(nc), _i32(m["edgesOnCell"].shape[1]))
        parts = [("GMBolusVel", d["normalGMBolusVelocity"])]
        if self.split:
            parts.append(("BaroclinicVel", st["normalBaroclinicVelocity"]))
        for part, field in parts:
            for suffix, level in edge_levels.items():
                u, t = am[f"normal{part}{suffix}"], am[f"tangential{part}{suffix}"]
                self._pick_velocity(u, field, level)
                self._tangential(t, u)
                self._rotate(am[f"zonal{part}{suffix}"], am[f"meridional{part}{suffix}"], u, t)
        if self.split:
            u, t = am["normalBarotropicVel"], am["tangentialBarotropicVel"]
            u[:ne] = st["normalBarotropicVelocity"].reshape(-1)[:ne]
            self._tangential(t, u)
            self._rotate(am["zonalBarotropicVel"], am["meridionalBarotropicVel"], u, t)
        for name, first, last in (("Topto0100", 1, l100), ("0100to0250", l100 + 1, l250),
                                  ("0250to0700", l250 + 1, l700), ("0700to2000", l700 + 1, l2000),
                                  ("2000toBottom", l2000 + 1, nl)):
            above = self.weight_above and name == "0100to0250"
            self.launch("ocn_hf_layer_average_v842", nc + 1, am[f"activeTracersAvg{name}"], tracers,
                        st["layerThickness"], m["maxLevelCell"], _i32(first), _i32(last), _i32(first - above),
                        _i32(nc), _i32(nl), _i32(2))
        self._speeds()
        if self.divergence:
            self.launch("ocn_hf_divergence_v842", nc, am["divergenceTransportVelAt250m"],
                        d["normalTransportVelocity"], m["dvEdge"], m["areaCell"], m["nEdgesOnCell"], m["edgesOnCell"],
                        m["edgeSignOnCell"], m["maxLevelCell"], _i32(l250), _i32(nc), _i32(nl),
                        _i32(m["edgesOnCell"].shape[1]))

    def _speeds(self) -> None:
        import cupy as cp
        am, d, st, m = self.pools["highFrequencyOutputAM"], self.diagnostics, self.state, self.mesh
        flux, depth = (cp.zeros(self.n_edges + 1, self.real) for _ in range(2))
        self.launch("ocn_hf_barotropic_edges_v842", self.n_edges, flux, depth, st["normalVelocity"],
                    st["layerThickness"], m["cellsOnEdge"], m["maxLevelEdgeTop"], _i32(self.n_edges),
                    _i32(self.n_levels))
        self.launch("ocn_hf_speeds_v842", self.n_cells, am["barotropicSpeed"], am["columnIntegratedSpeed"], flux,
                    depth, st["layerThickness"], d["kineticEnergyCell"], m["dcEdge"], m["dvEdge"], m["areaCell"],
                    m["nEdgesOnCell"], m["edgesOnCell"], m["maxLevelCell"], _i32(self.n_cells), _i32(self.n_levels),
                    _i32(m["edgesOnCell"].shape[1]))


#: the members this module runs, by Registry name: (class, var_struct)
MEMBERS = {"highFrequencyOutput": (HighFrequencyOutput, "highFrequencyOutputAM")}
